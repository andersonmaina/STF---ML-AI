"""
Safe formula expression engine using Python AST parsing.
Allows expressions like:
  "(close - ema(close, 50)) / atr(14)"
  "rsi(14) - 50"
  "(high - low) / close"

STRICT SECURITY WHITELIST:
- Allowed node types: Expression, BinOp, UnaryOp, Call, Name, Constant (Num), Add, Sub, Mult, Div, Mod, Pow, USub, UAdd
- Explicitly blocked: eval, exec, import, attributes (x.y), dunders (__), lambda, assignment, subscripting.
"""

import ast
import operator
from typing import Any, Callable, Dict
import numpy as np
import pandas as pd

from core.features.builtins import (
    calc_atr,
    calc_ema,
    calc_rsi,
    calc_sma,
)


class FormulaSecurityError(Exception):
    """Raised when an expression contains forbidden or dangerous AST constructs."""
    pass


# Safe binary operators
_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _helper_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=int(period), adjust=False).mean()


def _helper_sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=int(period)).mean()


def _helper_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / int(period), min_periods=int(period), adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / int(period), min_periods=int(period), adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _helper_shift(series: pd.Series, periods: int) -> pd.Series:
    p = int(periods)
    if p < 0:
        raise FormulaSecurityError(f"Negative shift({p}) is strictly forbidden by Leakage Guard!")
    return series.shift(p)


def _helper_log(series: pd.Series) -> pd.Series:
    return np.log(series.clip(lower=1e-8))


def _helper_abs(series: pd.Series) -> pd.Series:
    return series.abs()


class SafeFormulaEngine:
    """Parses and computes mathematical formulas over DataFrame columns without eval()."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        close = df["close"] if "close" in df.columns else (df.iloc[:, 0] if len(df.columns) > 0 else pd.Series(dtype=float))

        def _ema_fn(*args):
            if len(args) == 1:
                return _helper_ema(close, args[0])
            return _helper_ema(args[0], args[1])

        def _sma_fn(*args):
            if len(args) == 1:
                return _helper_sma(close, args[0])
            return _helper_sma(args[0], args[1])

        def _rsi_fn(*args):
            if len(args) == 1:
                return _helper_rsi(close, args[0])
            return _helper_rsi(args[0], args[1])

        def _vwap_fn(*args):
            from core.features.builtins import calc_vwap
            r_period = args[0] if len(args) > 0 else None
            vw_df = calc_vwap(self.df, rolling_period=r_period)
            return vw_df.iloc[:, 0]

        self._builtins: Dict[str, Callable] = {
            "ema": _ema_fn,
            "sma": _sma_fn,
            "rsi": _rsi_fn,
            "vwap": _vwap_fn,
            "shift": _helper_shift,
            "lag": _helper_shift,
            "log": _helper_log,
            "abs": _helper_abs,
            "sqrt": np.sqrt,
            "max": np.maximum,
            "min": np.minimum,
        }

    def evaluate(self, formula_str: str) -> pd.Series:
        """Parse formula AST, validate against whitelist, and evaluate safely."""
        try:
            tree = ast.parse(formula_str, mode="eval")
        except SyntaxError as e:
            raise FormulaSecurityError(f"Syntax error in formula '{formula_str}': {e}")

        # AST Security Audit
        self._audit_ast(tree)
        result = self._eval_node(tree.body)

        if isinstance(result, (int, float)):
            result = pd.Series(result, index=self.df.index)
        elif not isinstance(result, pd.Series):
            result = pd.Series(result, index=self.df.index)

        return result

    def _audit_ast(self, node: ast.AST) -> None:
        """Walk AST and reject any disallowed node types."""
        allowed_types = (
            ast.Expression,
            ast.BinOp,
            ast.UnaryOp,
            ast.Call,
            ast.Name,
            ast.Constant,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.Mod,
            ast.Pow,
            ast.USub,
            ast.UAdd,
            ast.Load,
        )

        for child in ast.walk(node):
            if not isinstance(child, allowed_types):
                raise FormulaSecurityError(
                    f"Forbidden expression construct: {type(child).__name__} is not allowed"
                )
            if isinstance(child, ast.Name):
                if child.id.startswith("__"):
                    raise FormulaSecurityError("Dunder identifiers are strictly forbidden")

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value

        elif isinstance(node, ast.Name):
            col_name = node.id.lower()
            if col_name in self.df.columns:
                return self.df[col_name]
            elif col_name in self._builtins:
                return self._builtins[col_name]
            # Special case for atr: if user writes atr(14), we provide helper
            elif col_name == "atr":
                def _atr_call(period=14):
                    return calc_atr(self.df, period=int(period))[f"atr_{period}"]
                return _atr_call
            else:
                raise FormulaSecurityError(f"Unknown variable or function: '{node.id}'")

        elif isinstance(node, ast.UnaryOp):
            op_func = _SAFE_OPERATORS.get(type(node.op))
            if not op_func:
                raise FormulaSecurityError(f"Unsupported unary operator: {type(node.op).__name__}")
            operand = self._eval_node(node.operand)
            return op_func(operand)

        elif isinstance(node, ast.BinOp):
            op_func = _SAFE_OPERATORS.get(type(node.op))
            if not op_func:
                raise FormulaSecurityError(f"Unsupported binary operator: {type(node.op).__name__}")
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            return op_func(left, right)

        elif isinstance(node, ast.Call):
            func = self._eval_node(node.func)
            if not callable(func):
                raise FormulaSecurityError(f"Target '{getattr(node.func, 'id', 'unknown')}' is not callable")

            args = [self._eval_node(arg) for arg in node.args]
            kwargs = {kw.arg: self._eval_node(kw.value) for kw in node.keywords}
            return func(*args, **kwargs)

        else:
            raise FormulaSecurityError(f"Unsupported AST node type: {type(node).__name__}")
