"""
Embedded Matplotlib Charts for CustomTkinter.
Supports dynamic Light and Dark mode rendering with iOS / Meta clean visual styling:
- Equity curves with subtle drawdown fill
- Feature distribution histograms
- Correlation heatmaps
- Walk-forward folds comparison
"""

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pandas as pd

from ui.theme import is_dark_mode


def get_chart_palette():
    dark = is_dark_mode()
    return {
        "fig_bg": "#181A20" if dark else "#FFFFFF",
        "ax_bg": "#21242C" if dark else "#F8FAFC",
        "text": "#F9FAFB" if dark else "#111827",
        "text_muted": "#9CA3AF" if dark else "#6B7280",
        "border": "#2E323B" if dark else "#E2E8F0",
        "grid": "#262933" if dark else "#EDF2F7",
        "primary": "#007AFF" if dark else "#0066FE",
        "accent": "#007AFF" if dark else "#0066FE",
        "danger": "#F87171" if dark else "#DC2626",
        "success": "#34D399" if dark else "#059669",
    }


def apply_chart_style(fig, ax):
    """Apply unified clean styling to figure and axes."""
    pal = get_chart_palette()
    fig.patch.set_facecolor(pal["fig_bg"])
    ax.set_facecolor(pal["ax_bg"])
    ax.tick_params(colors=pal["text_muted"], labelsize=8)
    ax.xaxis.label.set_color(pal["text"])
    ax.yaxis.label.set_color(pal["text"])
    for spine in ax.spines.values():
        spine.set_color(pal["border"])
        spine.set_linewidth(0.8)
    ax.grid(True, linestyle="-", alpha=0.6, color=pal["grid"], linewidth=0.7)


class EmbeddedChart:
    """Helper to embed and update Matplotlib figures on CustomTkinter frames."""

    def __init__(self, parent_widget, figsize=(6, 3.2), dpi=100):
        self.parent = parent_widget
        self.fig, self.ax = plt.subplots(figsize=figsize, dpi=dpi)
        apply_chart_style(self.fig, self.ax)
        self.fig.tight_layout(pad=2.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_widget)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def clear(self):
        self.ax.clear()
        apply_chart_style(self.fig, self.ax)

    def draw(self):
        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

    def plot_equity_curve(self, equity_curve: list):
        self.clear()
        pal = get_chart_palette()
        if not equity_curve:
            self.ax.text(0.5, 0.5, "No Trades Executed", color=pal["text_muted"], ha="center", va="center")
            self.draw()
            return

        eq = np.array(equity_curve)
        x = np.arange(len(eq))

        # Main equity line
        line_color = pal["primary"] if eq[-1] >= eq[0] else pal["danger"]
        self.ax.plot(x, eq, color=line_color, linewidth=2, label="Strategy Equity ($)")

        # Peak and drawdown fill
        peak = np.maximum.accumulate(eq)
        self.ax.fill_between(x, eq, peak, color=pal["danger"], alpha=0.18, label="Drawdown Region")

        self.ax.set_title("Strategy Equity Curve", color=pal["text"], fontsize=10, fontweight="bold", pad=8)
        self.ax.set_xlabel("Trades / Events", fontsize=8)
        self.ax.set_ylabel("Account Balance ($)", fontsize=8)
        self.ax.legend(facecolor=pal["ax_bg"], edgecolor=pal["border"], labelcolor=pal["text"], fontsize=8)
        self.draw()

    def plot_feature_distribution(self, series: pd.Series, feature_name: str):
        self.clear()
        pal = get_chart_palette()
        data = series.dropna().values
        if len(data) == 0:
            self.ax.text(0.5, 0.5, "No Data", color=pal["text_muted"], ha="center", va="center")
            self.draw()
            return

        self.ax.hist(data, bins=35, color=pal["primary"], alpha=0.8, edgecolor=pal["fig_bg"])
        self.ax.set_title(f"Distribution: {feature_name}", color=pal["text"], fontsize=10, fontweight="bold", pad=8)
        self.ax.set_xlabel("Value", fontsize=8)
        self.ax.set_ylabel("Frequency", fontsize=8)
        self.draw()

    def plot_correlation_heatmap(self, corr_matrix: pd.DataFrame):
        self.clear()
        pal = get_chart_palette()
        cols = list(corr_matrix.columns)
        n = len(cols)
        if n == 0:
            self.draw()
            return

        im = self.ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        self.ax.set_xticks(range(n))
        self.ax.set_yticks(range(n))
        self.ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7, color=pal["text"])
        self.ax.set_yticklabels(cols, fontsize=7, color=pal["text"])
        self.ax.set_title("Correlation Heatmap", color=pal["text"], fontsize=10, fontweight="bold", pad=8)
        self.draw()

    def plot_walk_forward_folds(self, fold_results: list):
        self.clear()
        pal = get_chart_palette()
        if not fold_results:
            self.draw()
            return

        indices = np.arange(len(fold_results))
        width = 0.35

        tr_sharpes = [f.train_sharpe for f in fold_results]
        te_sharpes = [f.test_sharpe for f in fold_results]

        self.ax.bar(indices - width/2, tr_sharpes, width, label="In-Sample Sharpe", color=pal["primary"], alpha=0.8)
        self.ax.bar(indices + width/2, te_sharpes, width, label="Out-of-Sample Sharpe", color=pal["success"], alpha=0.9)

        self.ax.set_xticks(indices)
        self.ax.set_xticklabels([f"Fold {f.fold_index}" for f in fold_results], fontsize=8, color=pal["text"])
        self.ax.set_title("Walk-Forward Efficiency per Fold", color=pal["text"], fontsize=10, fontweight="bold", pad=8)
        self.ax.set_ylabel("Sharpe Ratio", fontsize=8)
        self.ax.legend(facecolor=pal["ax_bg"], edgecolor=pal["border"], labelcolor=pal["text"], fontsize=8)
        self.draw()
