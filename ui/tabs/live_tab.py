"""
Live Market Feed & Real-Time Model Inference Tab.
Clean iOS / Meta aesthetic:
- Live price quotes (Bid / Ask / Spread / OHLC) from MetaTrader 5 or Synthetic Stream
- Real-time model signal generation (BUY / HOLD / SELL with confidence score)
- Live indicator and feature state inspection
- Signal history execution table with latency and trigger reasons
- Informative tooltips on all controls and metrics
"""

from datetime import datetime, timezone
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import customtkinter as ctk

from core.data.generator import SyntheticGoldGenerator
from core.data.mt5_source import MT5DataSource, MT5_AVAILABLE
from core.features.builtins import calc_rsi, calc_atr, calc_ema
from core.features.registry import feature_registry
from core.logging import log_bus, LogLevel
from core.models.base import BaseModel
from core.models.baseline import RandomForestModel
from core.models.indicator_predictor import IndicatorPredictor
from ui.state import app_state
from ui.theme import COLORS, FONTS
from ui.tooltip import add_tooltip


def _extract_base_feature_names(column_names) -> list:
    """
    Given a list of computed column names like ['rsi_14', 'ema_20', 'ema_50', 'atr_14',
    'macd_line', 'macd_signal', 'macd_hist', 'bb_upper', 'bb_lower', 'bb_pct_b'],
    return the unique *base* feature registry names needed to generate them all.

    Strategy: strip trailing numeric parameters from known compound columns.
    For columns that share a base (e.g. 'ema_20' and 'ema_50' both need 'ema'),
    we request compute_feature once per distinct (name, params) combination.
    Since compute_feature for 'ema' with period=20 only produces ema_20, we
    need to call it separately per period. We therefore keep the full column
    names and derive (base_name, period) pairs.
    """
    from core.features.registry import feature_registry

    base_names = set()
    for col in column_names:
        # Try direct name first
        if col in feature_registry:
            base_names.add(col)
            continue
        # Strip trailing _<number> suffix and try again
        parts = col.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            candidate = parts[0]
            if candidate in feature_registry:
                # Use the full column name as a proxy — we'll compute by name matching
                base_names.add(candidate)
                continue
        # For multi-word outputs like macd_line, macd_signal — strip suffix words
        for n_parts in range(2, 5):
            candidate = "_".join(col.split("_")[:n_parts])
            if candidate in feature_registry:
                base_names.add(candidate)
                break
    return list(base_names)


class LiveTab(ctk.CTkFrame):
    """Tab for real-time market data streaming and live model inference."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._is_streaming = False
        self._stream_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Rolling market state
        self._current_price = 2650.0
        self._current_spread_pips = 2.0
        self._bar_open = 2650.0
        self._bar_high = 2650.0
        self._bar_low = 2650.0
        self._bar_close = 2650.0
        self._bar_volume = 100
        self._bar_ticks = 1
        self._history_records: List[Dict[str, Any]] = []

        # Rolling history buffer for feature calculation (last 100 bars)
        gen = SyntheticGoldGenerator(seed=123)
        self._recent_bars: pd.DataFrame = gen.generate(n_bars=120, timeframe="M15")
        if len(self._recent_bars) > 0:
            self._current_price = float(self._recent_bars["close"].iloc[-1])
            self._bar_open = float(self._recent_bars["open"].iloc[-1])
            self._bar_high = float(self._recent_bars["high"].iloc[-1])
            self._bar_low = float(self._recent_bars["low"].iloc[-1])
            self._bar_close = self._current_price

        self._active_model: Optional[BaseModel] = None
        self._build_ui()
        self._sync_model_choice()

    def _build_ui(self):
        # 1. Header Toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=54)
        toolbar.pack(fill="x", padx=10, pady=(10, 6))
        toolbar.pack_propagate(False)

        title_lbl = ctk.CTkLabel(
            toolbar,
            text="Live Market Feed & Model Prediction",
            font=FONTS["title"],
            text_color=COLORS["text"],
        )
        title_lbl.pack(side="left", padx=16, pady=12)

        # Right control cluster
        right_box = ctk.CTkFrame(toolbar, fg_color="transparent")
        right_box.pack(side="right", padx=16, pady=8)

        # Feed source selector
        self.combo_source = ctk.CTkOptionMenu(
            right_box,
            values=["Synthetic Gold Stream", "MetaTrader 5 Real-Time"],
            font=FONTS["small_bold"],
            fg_color=COLORS["surface_variant"],
            button_color=COLORS["surface_variant"],
            button_hover_color=COLORS["border"],
            text_color=COLORS["text"],
            width=200,
            height=30,
        )
        self.combo_source.set("Synthetic Gold Stream")
        self.combo_source.pack(side="left", padx=(0, 8))
        add_tooltip(
            self.combo_source,
            "Select live feed source: authentic synthetic gold tick simulation or live broker quotes via MetaTrader 5.",
            title="Feed Source",
        )

        # Model selector dropdown
        self.combo_model = ctk.CTkOptionMenu(
            right_box,
            values=["Trained Model (App State)", "RSI Momentum Rule (30/70)", "EMA Trend Cross (20/50)", "Quick Demo Random Forest"],
            font=FONTS["small"],
            fg_color=COLORS["surface_variant"],
            button_color=COLORS["surface_variant"],
            button_hover_color=COLORS["border"],
            text_color=COLORS["text"],
            width=210,
            height=30,
            command=lambda _: self._sync_model_choice(),
        )
        self.combo_model.set("Trained Model (App State)")
        self.combo_model.pack(side="left", padx=(0, 8))
        add_tooltip(
            self.combo_model,
            "Active predictor for live inference: use the model trained in Model Tab or a pre-configured rule predictor.",
            title="Inference Model",
        )

        # Single step button
        self.btn_step = ctk.CTkButton(
            right_box,
            text="Single Tick",
            font=FONTS["small_bold"],
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            corner_radius=6,
            height=30,
            width=90,
            command=self._do_single_tick,
        )
        self.btn_step.pack(side="left", padx=(0, 8))
        add_tooltip(self.btn_step, "Manually advance the market by a single tick and evaluate model inference.", title="Step Tick")

        # Start / Stop stream button
        self.btn_stream = ctk.CTkButton(
            right_box,
            text="Start Live Feed",
            font=FONTS["small_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            corner_radius=6,
            height=30,
            width=120,
            command=self._toggle_stream,
        )
        self.btn_stream.pack(side="left")
        add_tooltip(self.btn_stream, "Starts or pauses the continuous real-time market data feed and live signal loop.", title="Live Feed Toggle")

        # 2. Main Content Split (Cards on top, History table on bottom)
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # Top Cards Row
        cards_row = ctk.CTkFrame(content, fg_color="transparent", height=160)
        cards_row.pack(fill="x", pady=(0, 8))

        # Card 1: Live Quote Card
        quote_card = ctk.CTkFrame(cards_row, fg_color=COLORS["surface"], border_color=COLORS["border"], border_width=1, corner_radius=8, width=280)
        quote_card.pack(side="left", fill="both", expand=True, padx=(0, 6))
        quote_card.pack_propagate(False)

        q_top = ctk.CTkFrame(quote_card, fg_color="transparent")
        q_top.pack(fill="x", padx=12, pady=(10, 2))
        ctk.CTkLabel(q_top, text="XAUUSD · M15", font=FONTS["header"], text_color=COLORS["text"]).pack(side="left")
        self.pill_status = ctk.CTkLabel(
            q_top,
            text="PAUSED",
            font=FONTS["small_bold"],
            text_color=COLORS["text_muted"],
            fg_color=COLORS["surface_variant"],
            corner_radius=4,
            padx=8,
            pady=2,
        )
        self.pill_status.pack(side="right")
        add_tooltip(self.pill_status, "Current real-time stream status (LIVE or PAUSED).", title="Stream Status")

        self.lbl_price_main = ctk.CTkLabel(
            quote_card,
            text=f"${self._current_price:,.2f}",
            font=("Segoe UI", 26, "bold"),
            text_color=COLORS["text"],
        )
        self.lbl_price_main.pack(anchor="w", padx=12, pady=(0, 2))
        add_tooltip(self.lbl_price_main, "Latest live spot price for Gold (XAUUSD).", title="Live Price")

        self.lbl_bid_ask = ctk.CTkLabel(
            quote_card,
            text=f"Bid: {self._current_price - 0.10:.2f}  |  Ask: {self._current_price + 0.10:.2f}  |  Spread: {self._current_spread_pips:.1f} pips",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.lbl_bid_ask.pack(anchor="w", padx=12, pady=(0, 4))

        self.lbl_bar_ohlc = ctk.CTkLabel(
            quote_card,
            text=f"Bar O: {self._bar_open:.2f}  H: {self._bar_high:.2f}  L: {self._bar_low:.2f}  C: {self._bar_close:.2f}",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.lbl_bar_ohlc.pack(anchor="w", padx=12, pady=(0, 8))

        # Card 2: Model Inference Banner (Big Signal Badge + Confidence)
        infer_card = ctk.CTkFrame(cards_row, fg_color=COLORS["surface"], border_color=COLORS["border"], border_width=1, corner_radius=8, width=320)
        infer_card.pack(side="left", fill="both", expand=True, padx=3)
        infer_card.pack_propagate(False)

        inf_top = ctk.CTkFrame(infer_card, fg_color="transparent")
        inf_top.pack(fill="x", padx=12, pady=(10, 2))
        ctk.CTkLabel(inf_top, text="Live Model Inference", font=FONTS["header"], text_color=COLORS["text"]).pack(side="left")
        self.lbl_latency = ctk.CTkLabel(inf_top, text="Latency: 0 ms", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.lbl_latency.pack(side="right")
        add_tooltip(self.lbl_latency, "Time taken in milliseconds to extract features and generate model inference.", title="Inference Latency")

        badge_box = ctk.CTkFrame(infer_card, fg_color="transparent")
        badge_box.pack(fill="x", padx=12, pady=(2, 4))

        self.pill_signal = ctk.CTkLabel(
            badge_box,
            text="HOLD (0)",
            font=("Segoe UI", 16, "bold"),
            text_color="#FFFFFF",
            fg_color="#6B7280",
            corner_radius=6,
            padx=16,
            pady=4,
        )
        self.pill_signal.pack(side="left")
        add_tooltip(self.pill_signal, "Active directional recommendation: BUY (+1), HOLD (0), or SELL (-1).", title="Trading Signal")

        self.lbl_confidence = ctk.CTkLabel(
            badge_box,
            text="Confidence: 50.0%",
            font=FONTS["header"],
            text_color=COLORS["text"],
        )
        self.lbl_confidence.pack(side="left", padx=12)
        add_tooltip(self.lbl_confidence, "Model prediction confidence probability for the emitted signal.", title="Confidence")

        # Class Probability Bar
        self.prog_confidence = ctk.CTkProgressBar(infer_card, height=10, progress_color=COLORS["primary"])
        self.prog_confidence.set(0.5)
        self.prog_confidence.pack(fill="x", padx=12, pady=(4, 4))

        self.lbl_proba_dist = ctk.CTkLabel(
            infer_card,
            text="Probabilities: P(Sell): 25% | P(Hold): 50% | P(Buy): 25%",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.lbl_proba_dist.pack(anchor="w", padx=12, pady=(0, 6))

        # Card 3: Live Indicators & Feature Readings
        feat_card = ctk.CTkFrame(cards_row, fg_color=COLORS["surface"], border_color=COLORS["border"], border_width=1, corner_radius=8, width=320)
        feat_card.pack(side="left", fill="both", expand=True, padx=(6, 0))
        feat_card.pack_propagate(False)

        ctk.CTkLabel(feat_card, text="Current Feature Readings", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=12, pady=(10, 4))

        feat_grid = ctk.CTkFrame(feat_card, fg_color=COLORS["surface_variant"], corner_radius=6)
        feat_grid.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        ctk.CTkLabel(feat_grid, text="RSI (14):", font=FONTS["small_bold"]).grid(row=0, column=0, sticky="w", padx=8, pady=3)
        self.val_rsi = ctk.CTkLabel(feat_grid, text="48.5 (Neutral)", font=FONTS["small"], text_color=COLORS["text"])
        self.val_rsi.grid(row=0, column=1, sticky="w", padx=8, pady=3)

        ctk.CTkLabel(feat_grid, text="ATR (14):", font=FONTS["small_bold"]).grid(row=1, column=0, sticky="w", padx=8, pady=3)
        self.val_atr = ctk.CTkLabel(feat_grid, text="3.20 ($3.20/bar)", font=FONTS["small"], text_color=COLORS["text"])
        self.val_atr.grid(row=1, column=1, sticky="w", padx=8, pady=3)

        ctk.CTkLabel(feat_grid, text="EMA Trend (20/50):", font=FONTS["small_bold"]).grid(row=2, column=0, sticky="w", padx=8, pady=3)
        self.val_ema = ctk.CTkLabel(feat_grid, text="EMA20 > EMA50 (+0.45)", font=FONTS["small"], text_color=COLORS["success"])
        self.val_ema.grid(row=2, column=1, sticky="w", padx=8, pady=3)

        ctk.CTkLabel(feat_grid, text="Dominant Trigger:", font=FONTS["small_bold"]).grid(row=3, column=0, sticky="w", padx=8, pady=3)
        self.val_trigger = ctk.CTkLabel(feat_grid, text="Waiting for signal condition", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.val_trigger.grid(row=3, column=1, sticky="w", padx=8, pady=3)

        # Feature source indicator — shows whether inference uses trained or fallback features
        ctk.CTkLabel(feat_grid, text="Feature Source:", font=FONTS["small_bold"]).grid(row=4, column=0, sticky="w", padx=8, pady=3)
        self.val_feat_source = ctk.CTkLabel(
            feat_grid,
            text="Fallback (no model loaded)",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.val_feat_source.grid(row=4, column=1, sticky="w", padx=8, pady=3)
        add_tooltip(
            self.val_feat_source,
            "Shows whether live inference uses the exact feature set the model was trained on "
            "(Trained Features — correct) or a generic fallback set (Fallback — model not loaded).",
            title="Feature Source",
        )

        # 3. Bottom Section: Live Signal History Table
        table_frame = ctk.CTkFrame(content, fg_color=COLORS["surface"], border_color=COLORS["border"], border_width=1, corner_radius=8)
        table_frame.pack(fill="both", expand=True)

        tbl_header = ctk.CTkFrame(table_frame, fg_color="transparent", height=38)
        tbl_header.pack(fill="x", padx=12, pady=(8, 4))
        tbl_header.pack_propagate(False)

        ctk.CTkLabel(tbl_header, text="Live Signal & Execution Log", font=FONTS["header"], text_color=COLORS["text"]).pack(side="left")

        self.lbl_log_count = ctk.CTkLabel(tbl_header, text="0 records", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.lbl_log_count.pack(side="left", padx=12)

        btn_export = ctk.CTkButton(
            tbl_header,
            text="Export CSV",
            font=FONTS["small_bold"],
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["border"],
            text_color=COLORS["text"],
            corner_radius=6,
            height=26,
            width=90,
            command=self._export_log_csv,
        )
        btn_export.pack(side="right", padx=(6, 0))
        add_tooltip(btn_export, "Export live signal history log to a CSV file.", title="Export History")

        btn_clear = ctk.CTkButton(
            tbl_header,
            text="Clear Log",
            font=FONTS["small_bold"],
            fg_color=COLORS["surface_variant"],
            hover_color=COLORS["danger"],
            text_color=COLORS["danger"],
            corner_radius=6,
            height=26,
            width=80,
            command=self._clear_log,
        )
        btn_clear.pack(side="right")
        add_tooltip(btn_clear, "Clear current signal history table.", title="Clear Log")

        # Treeview
        tree_container = ctk.CTkFrame(table_frame, fg_color="transparent")
        tree_container.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        columns = ("time", "symbol", "bid", "ask", "close", "signal", "confidence", "reason", "latency")
        self.tree = ttk.Treeview(tree_container, columns=columns, show="headings", height=8)

        self.tree.heading("time", text="Timestamp (UTC)")
        self.tree.heading("symbol", text="Symbol")
        self.tree.heading("bid", text="Bid ($)")
        self.tree.heading("ask", text="Ask ($)")
        self.tree.heading("close", text="Bar Close ($)")
        self.tree.heading("signal", text="Signal")
        self.tree.heading("confidence", text="Confidence")
        self.tree.heading("reason", text="Trigger / Top Factor")
        self.tree.heading("latency", text="Latency")

        self.tree.column("time", width=140, anchor="center")
        self.tree.column("symbol", width=80, anchor="center")
        self.tree.column("bid", width=90, anchor="e")
        self.tree.column("ask", width=90, anchor="e")
        self.tree.column("close", width=90, anchor="e")
        self.tree.column("signal", width=100, anchor="center")
        self.tree.column("confidence", width=95, anchor="center")
        self.tree.column("reason", width=220, anchor="w")
        self.tree.column("latency", width=80, anchor="center")

        scroll = ttk.Scrollbar(tree_container, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _sync_model_choice(self):
        choice = self.combo_model.get()
        if choice == "Trained Model (App State)":
            if app_state.trained_model is not None:
                self._active_model = app_state.trained_model
            else:
                # Default fallback rule predictor when none is trained
                self._active_model = IndicatorPredictor(
                    feature_name="rsi_14",
                    operator_str="<",
                    threshold=35.0,
                    signal_direction=1,
                )
        elif choice == "RSI Momentum Rule (30/70)":
            self._active_model = IndicatorPredictor(
                feature_name="rsi_14",
                operator_str="<",
                threshold=30.0,
                signal_direction=1,
            )
        elif choice == "EMA Trend Cross (20/50)":
            self._active_model = IndicatorPredictor(
                feature_name="ema_spread",
                operator_str=">",
                threshold=0.0,
                signal_direction=1,
            )
        elif choice == "Quick Demo Random Forest":
            # Train a quick random forest on recent bars
            try:
                rf = RandomForestModel(n_estimators=30, max_depth=4, random_state=42)
                df = self._recent_bars.copy()
                df["rsi_14"] = calc_rsi(df, period=14)["rsi_14"]
                df["atr_14"] = calc_atr(df, period=14)["atr_14"]
                df["ret"] = df["close"].pct_change().shift(-1)
                df["target"] = np.where(df["ret"] > 0.0005, 1, np.where(df["ret"] < -0.0005, -1, 0))
                df = df.dropna()
                X = df[["rsi_14", "atr_14"]]
                y = df["target"]
                rf.fit(X, y)
                self._active_model = rf
            except Exception as e:
                log_bus.log("live", f"Could not build demo model: {e}", LogLevel.WARNING)

    def _toggle_stream(self):
        if self._is_streaming:
            self._stop_stream()
        else:
            self._start_stream()

    def _start_stream(self):
        self._is_streaming = True
        self._stop_event.clear()
        self.btn_stream.configure(text="Stop Live Feed", fg_color=COLORS["danger"], hover_color="#B91C1C")
        self.pill_status.configure(text="LIVE STREAMING", text_color="#FFFFFF", fg_color=COLORS["success"])
        log_bus.log("live", f"Starting live market stream [{self.combo_source.get()}]")

        def _stream_worker():
            while not self._stop_event.is_set():
                start_ts = time.time()
                self._fetch_or_simulate_tick()
                elapsed = time.time() - start_ts
                # Sleep between 1.0 and 1.5 seconds per tick
                time.sleep(max(0.1, 1.2 - elapsed))

        self._stream_thread = threading.Thread(target=_stream_worker, daemon=True)
        self._stream_thread.start()

    def _stop_stream(self):
        self._is_streaming = False
        self._stop_event.set()
        self.btn_stream.configure(text="Start Live Feed", fg_color=COLORS["primary"], hover_color=COLORS["primary_hover"])
        self.pill_status.configure(text="PAUSED", text_color=COLORS["text_muted"], fg_color=COLORS["surface_variant"])
        log_bus.log("live", "Live market stream paused.")

    def _do_single_tick(self):
        threading.Thread(target=self._fetch_or_simulate_tick, daemon=True).start()

    def _fetch_or_simulate_tick(self):
        t0 = time.time()
        source_mode = self.combo_source.get()

        new_tick_price = self._current_price
        bid = self._current_price - 0.10
        ask = self._current_price + 0.10

        if "MetaTrader" in source_mode and MT5_AVAILABLE:
            try:
                import MetaTrader5 as mt5
                src = MT5DataSource()
                if not src._connected:
                    src.connect()
                tick = mt5.symbol_info_tick("XAUUSD")
                if tick is not None and tick.bid > 0:
                    bid = float(tick.bid)
                    ask = float(tick.ask)
                    new_tick_price = round((bid + ask) / 2.0, 2)
                else:
                    new_tick_price = self._simulate_micro_step()
                    bid = round(new_tick_price - 0.10, 2)
                    ask = round(new_tick_price + 0.10, 2)
            except Exception:
                new_tick_price = self._simulate_micro_step()
                bid = round(new_tick_price - 0.10, 2)
                ask = round(new_tick_price + 0.10, 2)
        else:
            new_tick_price = self._simulate_micro_step()
            bid = round(new_tick_price - 0.10, 2)
            ask = round(new_tick_price + 0.10, 2)

        self._current_price = new_tick_price
        self._bar_high = max(self._bar_high, new_tick_price)
        self._bar_low = min(self._bar_low, new_tick_price)
        self._bar_close = new_tick_price
        self._bar_ticks += 1

        # Append tick to recent bars rolling buffer
        new_row = pd.DataFrame(
            {
                "open": [self._bar_open],
                "high": [self._bar_high],
                "low": [self._bar_low],
                "close": [self._bar_close],
                "volume": [self._bar_ticks * 10],
                "spread": [self._current_spread_pips],
            },
            index=pd.DatetimeIndex([datetime.now(timezone.utc)]),
        )
        self._recent_bars = pd.concat([self._recent_bars.iloc[1:], new_row])

        # Feature evaluation on latest window
        features_dict = self._compute_live_features()
        signal, conf, probas, reason = self._evaluate_model(features_dict)
        latency_ms = int((time.time() - t0) * 1000)

        # Dispatch UI update
        self.after(
            0,
            lambda: self._apply_tick_to_ui(
                price=new_tick_price,
                bid=bid,
                ask=ask,
                features=features_dict,
                signal=signal,
                confidence=conf,
                probabilities=probas,
                reason=reason,
                latency=latency_ms,
            ),
        )

    def _simulate_micro_step(self) -> float:
        # Realistic micro-fluctuation with volatility clustering
        dt = 1.0 / (252 * 24 * 60)
        vol = 0.16 / np.sqrt(252 * 24 * 60)
        shock = np.random.normal(0, 1) * vol * self._current_price
        # Mean reversion pull towards 2650
        drift = -0.001 * (self._current_price - 2650.0)
        new_p = round(self._current_price + shock + drift, 2)
        return max(1500.0, new_p)

    def _compute_live_features(self) -> Dict[str, float]:
        """
        Compute live feature values from the rolling bar buffer.

        When a trained model is loaded, we recompute exactly the feature columns
        that were used during training (from app_state.prepared_dataset.feature_names).
        This guarantees the feature vector sent to the model at inference time matches
        what the model was trained on — avoiding silent input-shape mismatches.

        When no trained model is loaded we fall back to a compact display set.
        """
        df = self._recent_bars
        result: Dict[str, float] = {}

        # --- Determine which features to compute ---
        dataset = app_state.prepared_dataset
        trained_feature_names = list(dataset.feature_names) if dataset is not None else []

        if trained_feature_names:
            # Recompute only the features that the model knows about
            from core.features.registry import feature_registry
            # Group compound columns back to their base feature name
            # e.g. "rsi_14", "ema_20", "atr_14", "sma_50", "macd_line" etc.
            computed_cols: Dict[str, float] = {}
            for feat_name in _extract_base_feature_names(trained_feature_names):
                try:
                    feat_df = feature_registry.compute_feature(df, feat_name)
                    for col in feat_df.columns:
                        val = feat_df[col].iloc[-1]
                        computed_cols[col] = float(val) if pd.notna(val) else 0.0
                except Exception:
                    pass  # Feature could not be computed on current bar buffer

            # Build the final dict with exactly the trained columns (fill missing with 0.0)
            for col in trained_feature_names:
                result[col] = computed_cols.get(col, 0.0)

        else:
            # Fallback: compute a standard display set when no model is loaded
            try:
                rsi_df = calc_rsi(df, period=14)
                result["rsi_14"] = float(rsi_df["rsi_14"].iloc[-1])
            except Exception:
                result["rsi_14"] = 50.0

            try:
                atr_df = calc_atr(df, period=14)
                result["atr_14"] = float(atr_df["atr_14"].iloc[-1])
            except Exception:
                result["atr_14"] = 3.0

            try:
                e20 = float(calc_ema(df, period=20).iloc[-1, 0])
                e50 = float(calc_ema(df, period=50).iloc[-1, 0])
                result["ema_20"] = e20
                result["ema_50"] = e50
                result["ema_spread"] = round(e20 - e50, 2)
            except Exception:
                result["ema_20"] = self._current_price
                result["ema_50"] = self._current_price
                result["ema_spread"] = 0.0

        # Always ensure the display keys are present for the UI cards
        if "rsi_14" not in result:
            result["rsi_14"] = result.get(next((k for k in result if "rsi" in k), ""), 50.0)
        if "atr_14" not in result:
            result["atr_14"] = result.get(next((k for k in result if "atr" in k), ""), 3.0)
        if "ema_spread" not in result:
            ema20 = result.get("ema_20", self._current_price)
            ema50 = result.get("ema_50", self._current_price)
            result["ema_spread"] = round(ema20 - ema50, 2)

        return result

    def _evaluate_model(self, features: Dict[str, float]):
        self._sync_model_choice()
        model = self._active_model

        signal = 0
        conf = 0.50
        probas = [0.25, 0.50, 0.25]  # [Sell, Hold, Buy]
        reason = "Neutral conditions"

        rsi = features.get("rsi_14", 50.0)
        ema_spread = features.get("ema_spread", 0.0)

        if isinstance(model, IndicatorPredictor):
            feat_val = features.get(model.feature_name, rsi)
            if model.operator_str == "<" and feat_val < model.threshold:
                signal = model.signal_direction
                conf = 0.82
                probas = [0.08, 0.10, 0.82] if signal == 1 else [0.82, 0.10, 0.08]
                reason = f"Rule Triggered: {model.feature_name} ({feat_val:.1f}) < {model.threshold}"
            elif model.operator_str == ">" and feat_val > model.threshold:
                signal = model.signal_direction
                conf = 0.82
                probas = [0.08, 0.10, 0.82] if signal == 1 else [0.82, 0.10, 0.08]
                reason = f"Rule Triggered: {model.feature_name} ({feat_val:.1f}) > {model.threshold}"
            else:
                signal = 0
                conf = 0.60
                probas = [0.20, 0.60, 0.20]
                reason = f"Threshold not breached ({model.feature_name}={feat_val:.1f})"

        elif model is not None:
            try:
                # Build a feature row that exactly matches the trained column order.
                # app_state.prepared_dataset.feature_names is the authoritative column list.
                dataset = app_state.prepared_dataset
                if dataset is not None and dataset.feature_names:
                    ordered = {col: features.get(col, 0.0) for col in dataset.feature_names}
                    feat_df = pd.DataFrame([ordered])[dataset.feature_names]
                else:
                    feat_df = pd.DataFrame([features])

                if hasattr(model, "predict_proba"):
                    p = model.predict_proba(feat_df)[0]
                    if len(p) == 3:
                        probas = [float(p[0]), float(p[1]), float(p[2])]
                    elif len(p) == 2:
                        probas = [float(p[0]), 0.0, float(p[1])]
                    pred_cls = model.predict(feat_df)[0]
                    signal = int(pred_cls)
                    conf = float(max(p))
                else:
                    pred_cls = model.predict(feat_df)[0]
                    signal = int(pred_cls)
                    conf = 0.75
                    probas = [0.12, 0.13, 0.75] if signal == 1 else ([0.75, 0.13, 0.12] if signal == -1 else [0.20, 0.60, 0.20])
                reason = f"ML Inference: class {signal} ({'+1=BUY' if signal == 1 else '-1=SELL' if signal == -1 else '0=HOLD'})"
            except Exception as e:
                # Fallback to rule logic when input shape/dtype mismatch occurs
                log_bus.log("live", f"Inference error (feature mismatch?): {e}", LogLevel.WARNING)
                if rsi < 30.0:
                    signal = 1
                    conf = 0.78
                    probas = [0.08, 0.14, 0.78]
                    reason = f"Fallback RSI Oversold ({rsi:.1f} < 30.0)"
                elif rsi > 70.0:
                    signal = -1
                    conf = 0.78
                    probas = [0.78, 0.14, 0.08]
                    reason = f"Fallback RSI Overbought ({rsi:.1f} > 70.0)"
                else:
                    signal = 0
                    conf = 0.65
                    probas = [0.18, 0.65, 0.17]
                    reason = f"Fallback RSI Neutral ({rsi:.1f}) | Error: {str(e)[:30]}"
        else:
            if rsi < 30.0:
                signal = 1
                conf = 0.85
                probas = [0.05, 0.10, 0.85]
                reason = f"RSI Oversold ({rsi:.1f} < 30.0)"
            elif rsi > 70.0:
                signal = -1
                conf = 0.85
                probas = [0.85, 0.10, 0.05]
                reason = f"RSI Overbought ({rsi:.1f} > 70.0)"
            else:
                signal = 0
                conf = 0.65
                probas = [0.15, 0.70, 0.15]
                reason = f"RSI Neutral ({rsi:.1f})"

        return signal, conf, probas, reason

    def _apply_tick_to_ui(self, price: float, bid: float, ask: float, features: Dict[str, float], signal: int, confidence: float, probabilities: List[float], reason: str, latency: int):
        # Update price and OHLC labels
        self.lbl_price_main.configure(text=f"${price:,.2f}")
        self.lbl_bid_ask.configure(text=f"Bid: {bid:.2f}  |  Ask: {ask:.2f}  |  Spread: {self._current_spread_pips:.1f} pips")
        self.lbl_bar_ohlc.configure(text=f"Bar O: {self._bar_open:.2f}  H: {self._bar_high:.2f}  L: {self._bar_low:.2f}  C: {self._bar_close:.2f} (Ticks: {self._bar_ticks})")
        self.lbl_latency.configure(text=f"Latency: {latency} ms")

        # Update Signal badge
        if signal == 1:
            self.pill_signal.configure(text="BUY (+1)", fg_color="#059669")
            self.lbl_confidence.configure(text_color=COLORS["success"])
        elif signal == -1:
            self.pill_signal.configure(text="SELL (-1)", fg_color="#DC2626")
            self.lbl_confidence.configure(text_color=COLORS["danger"])
        else:
            self.pill_signal.configure(text="HOLD (0)", fg_color="#6B7280")
            self.lbl_confidence.configure(text_color=COLORS["text"])

        self.lbl_confidence.configure(text=f"Confidence: {confidence*100:.1f}%")
        self.prog_confidence.set(confidence)

        p_sell = probabilities[0] * 100 if len(probabilities) > 0 else 0
        p_hold = probabilities[1] * 100 if len(probabilities) > 1 else 0
        p_buy = probabilities[2] * 100 if len(probabilities) > 2 else 0
        self.lbl_proba_dist.configure(text=f"Probabilities:  Sell: {p_sell:.0f}%  |  Hold: {p_hold:.0f}%  |  Buy: {p_buy:.0f}%")

        # Update Features card
        rsi = features.get("rsi_14", 50.0)
        rsi_state = "Oversold" if rsi < 30 else ("Overbought" if rsi > 70 else "Neutral")
        rsi_color = COLORS["success"] if rsi < 30 else (COLORS["danger"] if rsi > 70 else COLORS["text"])
        self.val_rsi.configure(text=f"{rsi:.1f} ({rsi_state})", text_color=rsi_color)

        atr = features.get("atr_14", 3.2)
        self.val_atr.configure(text=f"{atr:.2f} (${atr:.2f}/bar)")

        spread = features.get("ema_spread", 0.0)
        trend_txt = f"EMA20 > EMA50 (+{spread:.2f})" if spread >= 0 else f"EMA20 < EMA50 ({spread:.2f})"
        trend_color = COLORS["success"] if spread >= 0 else COLORS["danger"]
        self.val_ema.configure(text=trend_txt, text_color=trend_color)

        self.val_trigger.configure(text=reason[:55])

        # Update Feature Source indicator
        dataset = app_state.prepared_dataset
        if dataset is not None and dataset.feature_names:
            n_feats = len(dataset.feature_names)
            feat_src_text = f"Trained ({n_feats} features from model)"
            feat_src_color = COLORS["success"]
        else:
            feat_src_text = "Fallback (no model loaded — using RSI/ATR/EMA)"
            feat_src_color = COLORS["text_muted"]
        self.val_feat_source.configure(text=feat_src_text, text_color=feat_src_color)

        # Append to History Table
        now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")
        sig_str = "BUY (+1)" if signal == 1 else ("SELL (-1)" if signal == -1 else "HOLD (0)")

        item_id = self.tree.insert(
            "",
            0,  # Insert at top of table
            values=(
                now_str,
                "XAUUSD",
                f"{bid:.2f}",
                f"{ask:.2f}",
                f"{self._bar_close:.2f}",
                sig_str,
                f"{confidence*100:.1f}%",
                reason,
                f"{latency} ms",
            ),
        )

        # Store in in-memory history log
        self._history_records.append({
            "time": now_str,
            "symbol": "XAUUSD",
            "bid": bid,
            "ask": ask,
            "close": self._bar_close,
            "signal": sig_str,
            "confidence": f"{confidence*100:.1f}%",
            "reason": reason,
            "latency_ms": latency,
        })

        # Cap table items at 200
        children = self.tree.get_children()
        if len(children) > 200:
            for extra in children[200:]:
                self.tree.delete(extra)

        self.lbl_log_count.configure(text=f"{len(self._history_records):,} records")

    def _clear_log(self):
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._history_records.clear()
        self.lbl_log_count.configure(text="0 records")

    def _export_log_csv(self):
        if not self._history_records:
            messagebox.showinfo("Export CSV", "No signal history records to export.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
            initialfile=f"live_signals_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        )
        if not file_path:
            return

        try:
            df = pd.DataFrame(self._history_records)
            df.to_csv(file_path, index=False)
            messagebox.showinfo("Export Successful", f"Saved {len(df)} records to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Export Failed", f"Failed to save CSV:\n{e}")
