"""
Phase 4 — Drag-and-Drop Rule Canvas Tab.

Provides a visual, interactive canvas for building trading signal logic
without writing code. Users drag indicator blocks onto the canvas, connect
them with AND/OR wires, set thresholds and operators, then compile the
visual tree into a live IndicatorPredictor model.

Architecture:
  - RulesTab (CTkFrame)  — hosts the sidebar + canvas + preview panel
  - RuleBlock            — draggable indicator widget drawn on tk.Canvas
  - WireConnector        — logical link between two RuleBlock outputs
  - RuleCompiler         — converts the graph into Python rule string
                           and an IndicatorPredictor config
"""

from __future__ import annotations

import json
import tkinter as tk
from tkinter import messagebox, simpledialog
from typing import Any, Dict, List, Optional, Tuple
import customtkinter as ctk

from core.logging import log_bus, LogLevel
from core.models.indicator_predictor import IndicatorPredictor
from core.config import ModelConfig
from ui.state import app_state
from ui.theme import COLORS, FONTS, is_dark_mode, get_color
from ui.tooltip import add_tooltip


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

BLOCK_W = 160
BLOCK_H = 72
PORT_R  = 6          # radius of connection port circles
GRID    = 20         # snap-to-grid in pixels

AVAILABLE_INDICATORS = [
    "RSI",
    "EMA",
    "SMA",
    "MACD",
    "ATR",
    "Bollinger %B",
    "Stochastic %K",
    "ADX",
    "Returns",
    "Hour of Day",
    "Candle Body",
    "Custom Column",
]

OPERATORS = ["<", "<=", ">", ">=", "==", "!="]
JOIN_OPS  = ["AND", "OR"]


# ─────────────────────────────────────────────────────────────────────────────
# Data model for one node on the canvas
# ─────────────────────────────────────────────────────────────────────────────

class BlockNode:
    """In-memory representation of a single rule block."""

    _id_counter: int = 0

    def __init__(
        self,
        indicator: str,
        x: float,
        y: float,
        operator: str = "<",
        threshold: float = 30.0,
        period: int = 14,
        join_op: str = "AND",
        label: str = "Signal",
    ):
        BlockNode._id_counter += 1
        self.node_id: int = BlockNode._id_counter
        self.indicator = indicator
        self.x = x
        self.y = y
        self.operator = operator
        self.threshold = threshold
        self.period = period
        self.join_op = join_op          # how this block joins to parent
        self.label = label
        # Canvas item IDs (set when drawn)
        self.canvas_rect: Optional[int] = None
        self.canvas_texts: List[int] = []
        self.output_port: Optional[int] = None
        self.input_port: Optional[int] = None

    def feature_column(self) -> str:
        """Return the DataFrame column name this block targets."""
        ind = self.indicator.lower().replace(" ", "_").replace("%", "pct")
        if self.period and self.indicator in ("RSI", "EMA", "SMA", "ATR",
                                               "Stochastic %K", "ADX"):
            return f"{ind}_{self.period}"
        return ind

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id":   self.node_id,
            "indicator": self.indicator,
            "x":         self.x,
            "y":         self.y,
            "operator":  self.operator,
            "threshold": self.threshold,
            "period":    self.period,
            "join_op":   self.join_op,
            "label":     self.label,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BlockNode":
        node = cls(
            indicator=d["indicator"],
            x=d["x"], y=d["y"],
            operator=d.get("operator", "<"),
            threshold=d.get("threshold", 30.0),
            period=d.get("period", 14),
            join_op=d.get("join_op", "AND"),
            label=d.get("label", "Signal"),
        )
        node.node_id = d["node_id"]
        return node


# ─────────────────────────────────────────────────────────────────────────────
# Rule compiler
# ─────────────────────────────────────────────────────────────────────────────

class RuleCompiler:
    """
    Converts a list of BlockNodes with wire connections into:
      1. A human-readable Python-like rule string (shown in preview).
      2. An IndicatorPredictor that evaluates the first leaf node.
    """

    def compile_to_rule_string(
        self,
        nodes: List[BlockNode],
        wires: List[Tuple[int, int]],
    ) -> str:
        if not nodes:
            return "# No blocks on canvas."

        # Build adjacency for display
        clauses: List[str] = []
        for node in nodes:
            col = node.feature_column()
            clause = f"{col} {node.operator} {node.threshold}"
            clauses.append(clause)

        if len(clauses) == 1:
            return f"signal = {clauses[0]}"

        # Join using the join_op of downstream nodes
        parts = [clauses[0]]
        for i, node in enumerate(nodes[1:], start=1):
            parts.append(node.join_op)
            parts.append(clauses[i])
        return "signal = (" + " ".join(parts) + ")"

    def compile_to_indicator_predictor(
        self,
        nodes: List[BlockNode],
        wires: List[Tuple[int, int]],
    ) -> Optional[IndicatorPredictor]:
        """
        Returns a simple IndicatorPredictor using the first (root) block.
        Multi-block logic is logged but IndicatorPredictor is kept single-rule
        for the current phase; full multi-condition chaining planned for Phase 5.
        """
        if not nodes:
            return None

        root = nodes[0]
        predictor = IndicatorPredictor(
            feature_name=root.feature_column(),
            operator_str=root.operator,
            threshold=root.threshold,
        )
        return predictor


# ─────────────────────────────────────────────────────────────────────────────
# Block editor dialog
# ─────────────────────────────────────────────────────────────────────────────

class BlockEditorDialog(ctk.CTkToplevel):
    """Modal dialog to configure a BlockNode's parameters."""

    def __init__(self, parent, node: BlockNode):
        super().__init__(parent)
        self.title(f"Edit Block — {node.indicator}")
        self.resizable(False, False)
        self.grab_set()
        self.node = node
        self.result: Optional[BlockNode] = None
        self._build()

    def _build(self):
        pad = {"padx": 12, "pady": 6}

        ctk.CTkLabel(self, text="Indicator:", font=FONTS["body_bold"]).grid(row=0, column=0, sticky="w", **pad)
        self.combo_ind = ctk.CTkComboBox(self, values=AVAILABLE_INDICATORS, width=160)
        self.combo_ind.set(self.node.indicator)
        self.combo_ind.grid(row=0, column=1, **pad)

        ctk.CTkLabel(self, text="Period:", font=FONTS["body_bold"]).grid(row=1, column=0, sticky="w", **pad)
        self.entry_period = ctk.CTkEntry(self, width=80)
        self.entry_period.insert(0, str(self.node.period))
        self.entry_period.grid(row=1, column=1, sticky="w", **pad)

        ctk.CTkLabel(self, text="Operator:", font=FONTS["body_bold"]).grid(row=2, column=0, sticky="w", **pad)
        self.combo_op = ctk.CTkComboBox(self, values=OPERATORS, width=80)
        self.combo_op.set(self.node.operator)
        self.combo_op.grid(row=2, column=1, sticky="w", **pad)

        ctk.CTkLabel(self, text="Threshold:", font=FONTS["body_bold"]).grid(row=3, column=0, sticky="w", **pad)
        self.entry_th = ctk.CTkEntry(self, width=80)
        self.entry_th.insert(0, str(self.node.threshold))
        self.entry_th.grid(row=3, column=1, sticky="w", **pad)

        ctk.CTkLabel(self, text="Join Logic:", font=FONTS["body_bold"]).grid(row=4, column=0, sticky="w", **pad)
        self.combo_join = ctk.CTkComboBox(self, values=JOIN_OPS, width=80)
        self.combo_join.set(self.node.join_op)
        self.combo_join.grid(row=4, column=1, sticky="w", **pad)

        ctk.CTkLabel(self, text="Label:", font=FONTS["body_bold"]).grid(row=5, column=0, sticky="w", **pad)
        self.entry_label = ctk.CTkEntry(self, width=160)
        self.entry_label.insert(0, self.node.label)
        self.entry_label.grid(row=5, column=1, **pad)

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.grid(row=6, column=0, columnspan=2, pady=10)

        ctk.CTkButton(btn_row, text="Apply", fg_color=COLORS["primary"],
                      command=self._apply).pack(side="left", padx=8)
        ctk.CTkButton(btn_row, text="Cancel", fg_color=COLORS["surface_variant"],
                      command=self.destroy).pack(side="left", padx=8)

    def _apply(self):
        try:
            self.node.indicator = self.combo_ind.get()
            self.node.period    = int(self.entry_period.get())
            self.node.operator  = self.combo_op.get()
            self.node.threshold = float(self.entry_th.get())
            self.node.join_op   = self.combo_join.get()
            self.node.label     = self.entry_label.get()
            self.result = self.node
            self.destroy()
        except ValueError as e:
            messagebox.showerror("Validation Error", f"Invalid value: {e}", parent=self)


# ─────────────────────────────────────────────────────────────────────────────
# Main Rules Tab
# ─────────────────────────────────────────────────────────────────────────────

class RulesTab(ctk.CTkFrame):
    """
    Phase 4: Drag-and-drop rule-block canvas.

    Left sidebar   — Indicator palette (drag sources).
    Center canvas  — Drawing area for blocks and wires.
    Right panel    — Live rule preview string + compile action.
    """

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.nodes: List[BlockNode] = []
        self.wires: List[Tuple[int, int]] = []   # (src_node_id, dst_node_id)
        self._drag_start: Optional[Tuple[float, float]] = None
        self._drag_node:  Optional[BlockNode] = None
        self._pending_wire_src: Optional[BlockNode] = None
        self.compiler = RuleCompiler()
        self._build_ui()

    # ── UI Layout ──────────────────────────────────────────────────────────

    def _build_ui(self):
        # Header
        header = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=52)
        header.pack(fill="x", padx=10, pady=(10, 6))
        header.pack_propagate(False)

        ctk.CTkLabel(header, text="Visual Rule Builder", font=FONTS["title"],
                     text_color=COLORS["text"]).pack(side="left", padx=16, pady=12)

        btn_compile = ctk.CTkButton(header, text="Compile to Predictor",
                      fg_color=COLORS["primary"], hover_color=COLORS["primary_hover"],
                      font=FONTS["small_bold"], corner_radius=6, height=30,
                      command=self._compile_to_model)
        btn_compile.pack(side="right", padx=(4, 16), pady=10)
        add_tooltip(btn_compile, "Compiles active canvas blocks into an executable IndicatorPredictor and assigns it to app_state.", title="Compile Rules")

        btn_clear = ctk.CTkButton(header, text="Clear Canvas",
                      fg_color=COLORS["surface_variant"], text_color=COLORS["danger"],
                      hover_color=COLORS["danger"], font=FONTS["small_bold"],
                      corner_radius=6, height=30,
                      command=self._clear_canvas)
        btn_clear.pack(side="right", padx=4, pady=10)
        add_tooltip(btn_clear, "Removes all blocks and wire connections from the canvas.", title="Clear")

        btn_export = ctk.CTkButton(header, text="Export JSON",
                      fg_color=COLORS["surface_variant"], text_color=COLORS["text"],
                      hover_color=COLORS["border"], font=FONTS["small_bold"],
                      corner_radius=6, height=30,
                      command=self._export_json)
        btn_export.pack(side="right", padx=4, pady=10)
        add_tooltip(btn_export, "Serializes the visual block graph to JSON format for reuse and storage.", title="Export JSON")

        # Main body: sidebar | canvas | preview
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 6))

        # ── Left sidebar: Indicator palette ───────────────────────────────
        sidebar = ctk.CTkFrame(body, fg_color=COLORS["surface"], border_color=COLORS["border"], border_width=1, corner_radius=8, width=170)
        sidebar.pack(side="left", fill="y", padx=(0, 6), pady=0)
        sidebar.pack_propagate(False)

        ctk.CTkLabel(sidebar, text="Palette", font=FONTS["header"],
                     text_color=COLORS["text"]).pack(pady=(12, 2))

        ctk.CTkLabel(sidebar, text="Click to place block", font=FONTS["small"],
                     text_color=COLORS["text_muted"]).pack(pady=(0, 8))

        self._sidebar_buttons: List[ctk.CTkButton] = []
        for ind in AVAILABLE_INDICATORS:
            btn = ctk.CTkButton(
                sidebar,
                text=ind,
                font=FONTS["small"],
                fg_color=COLORS["surface_variant"],
                hover_color=COLORS["primary"],
                text_color=COLORS["text"],
                corner_radius=5,
                height=26,
                command=lambda i=ind: self._add_block(i),
            )
            btn.pack(fill="x", padx=10, pady=2)
            add_tooltip(btn, f"Add {ind} block to the canvas.", title=ind)
            self._sidebar_buttons.append(btn)

        # ── Center: Canvas ────────────────────────────────────────────────
        canvas_frame = ctk.CTkFrame(body, fg_color=COLORS["surface"], border_color=COLORS["border"], border_width=1, corner_radius=8)
        canvas_frame.pack(side="left", fill="both", expand=True, padx=(0, 6), pady=0)

        ctk.CTkLabel(canvas_frame, text="Canvas (drag blocks, right-click to edit or wire)",
                     font=FONTS["small"], text_color=COLORS["text_muted"]).pack(anchor="w", padx=12, pady=(8, 2))

        canvas_bg = "#181A20" if is_dark_mode() else "#FAFAFC"
        self.canvas = tk.Canvas(
            canvas_frame,
            bg=canvas_bg,
            highlightthickness=0,
            cursor="crosshair",
        )
        self.canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Scroll
        h_scroll = ctk.CTkScrollbar(canvas_frame, orientation="horizontal",
                                     command=self.canvas.xview)
        h_scroll.pack(fill="x", padx=4, pady=(0, 4))
        v_scroll = ctk.CTkScrollbar(canvas_frame, orientation="vertical",
                                     command=self.canvas.yview)
        v_scroll.pack(side="right", fill="y", padx=(0, 4), pady=4)
        self.canvas.configure(
            xscrollcommand=h_scroll.set,
            yscrollcommand=v_scroll.set,
            scrollregion=(0, 0, 2000, 1500),
        )

        self._draw_grid()

        # Canvas mouse events
        self.canvas.bind("<ButtonPress-1>",   self._on_canvas_press)
        self.canvas.bind("<B1-Motion>",        self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>",  self._on_canvas_release)
        self.canvas.bind("<Double-Button-1>",  self._on_canvas_double)
        self.canvas.bind("<Button-3>",         self._on_right_click)

        # ── Right panel: Rule preview ─────────────────────────────────────
        right = ctk.CTkFrame(body, fg_color=COLORS["surface"], border_color=COLORS["border"], border_width=1, corner_radius=8, width=280)
        right.pack(side="right", fill="y", padx=(0, 0), pady=0)
        right.pack_propagate(False)

        ctk.CTkLabel(right, text="Signal Rule Logic", font=FONTS["header"],
                     text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(12, 2))

        self.txt_preview = ctk.CTkTextbox(right, font=FONTS["code"] if "code" in FONTS else FONTS["small"],
                                           fg_color=COLORS["surface_variant"],
                                           text_color=COLORS["text"],
                                           wrap="word",
                                           height=130)
        self.txt_preview.pack(fill="x", padx=12, pady=4)

        ctk.CTkLabel(right, text="Canvas Elements", font=FONTS["small_bold"],
                     text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(10, 2))

        self.lbl_block_count = ctk.CTkLabel(right, text="0 blocks, 0 wires",
                                             font=FONTS["small"], text_color=COLORS["text_muted"])
        self.lbl_block_count.pack(anchor="w", padx=16)

        # Block list
        list_frame = ctk.CTkScrollableFrame(right, fg_color=COLORS["surface_variant"], corner_radius=6, height=190)
        list_frame.pack(fill="x", padx=12, pady=6)
        self.block_list_frame = list_frame

        ctk.CTkLabel(right, text="Status", font=FONTS["small_bold"],
                     text_color=COLORS["text"]).pack(anchor="w", padx=16, pady=(6, 2))
        self.lbl_compile_status = ctk.CTkLabel(right, text="Ready.",
                                                font=FONTS["small"],
                                                text_color=COLORS["text_muted"],
                                                wraplength=250)
        self.lbl_compile_status.pack(anchor="w", padx=16, pady=(0, 10))

    # ── Grid background ───────────────────────────────────────────────────

    def _draw_grid(self):
        """Draw subtle dot grid on the canvas."""
        self.canvas.delete("grid")
        grid_col = get_color("border")
        for x in range(0, 2000, GRID):
            for y in range(0, 1500, GRID):
                self.canvas.create_oval(x - 1, y - 1, x + 1, y + 1,
                                        fill=grid_col, outline="",
                                        tags="grid")

    # ── Block management ─────────────────────────────────────────────────

    def _add_block(self, indicator: str, x: float = 100, y: float = 100):
        """Add a new BlockNode at the given canvas position."""
        # Snap to grid
        x = round(x / GRID) * GRID
        y = round(y / GRID) * GRID

        # Offset if overlapping
        while any(abs(n.x - x) < BLOCK_W and abs(n.y - y) < BLOCK_H for n in self.nodes):
            x += GRID * 2
            y += GRID * 2

        node = BlockNode(indicator=indicator, x=x, y=y)
        self.nodes.append(node)
        self._draw_block(node)
        self._refresh_sidebar()
        self._refresh_preview()
        log_bus.log("rules_canvas", f"Added block: {indicator} (id={node.node_id})")

    def _draw_block(self, node: BlockNode):
        """Render a BlockNode onto the canvas."""
        x, y = node.x, node.y
        fill_color = self._block_color(node.indicator)
        border_col = get_color("primary")

        rect = self.canvas.create_rectangle(
            x, y, x + BLOCK_W, y + BLOCK_H,
            fill=fill_color,
            outline=border_col,
            width=2,
            tags=(f"block_{node.node_id}", "block"),
        )
        node.canvas_rect = rect

        # Title
        t1 = self.canvas.create_text(
            x + BLOCK_W // 2, y + 14,
            text=node.indicator,
            font=("Consolas", 9, "bold"),
            fill="#FFFFFF" if is_dark_mode() else "#111827",
            tags=(f"block_{node.node_id}", "block"),
        )
        # Operator + threshold
        t2 = self.canvas.create_text(
            x + BLOCK_W // 2, y + 32,
            text=f"{node.operator} {node.threshold}",
            font=("Consolas", 9),
            fill=get_color("primary"),
            tags=(f"block_{node.node_id}", "block"),
        )
        # Period + join
        t3 = self.canvas.create_text(
            x + BLOCK_W // 2, y + 50,
            text=f"Period={node.period}  [{node.join_op}]",
            font=("Consolas", 8),
            fill=get_color("text_muted"),
            tags=(f"block_{node.node_id}", "block"),
        )
        node.canvas_texts = [t1, t2, t3]

        # Input port (left)
        ip = self.canvas.create_oval(
            x - PORT_R, y + BLOCK_H // 2 - PORT_R,
            x + PORT_R, y + BLOCK_H // 2 + PORT_R,
            fill=get_color("surface_variant"),
            outline=get_color("primary"),
            tags=(f"port_in_{node.node_id}", "port"),
        )
        node.input_port = ip

        # Output port (right)
        op = self.canvas.create_oval(
            x + BLOCK_W - PORT_R, y + BLOCK_H // 2 - PORT_R,
            x + BLOCK_W + PORT_R, y + BLOCK_H // 2 + PORT_R,
            fill=get_color("primary"),
            outline=get_color("primary"),
            tags=(f"port_out_{node.node_id}", "port"),
        )
        node.output_port = op

    def _block_color(self, indicator: str) -> str:
        dark = is_dark_mode()
        mapping_dark = {
            "RSI":           "#1e3a5f",
            "EMA":           "#1f3d2b",
            "SMA":           "#1f3d2b",
            "MACD":          "#2d1f3d",
            "ATR":           "#3d2b1f",
            "Bollinger %B":  "#1f2d3d",
            "Stochastic %K": "#2d1f1f",
            "ADX":           "#1f2b2d",
        }
        mapping_light = {
            "RSI":           "#EFF6FF",
            "EMA":           "#ECFDF5",
            "SMA":           "#ECFDF5",
            "MACD":          "#FAF5FF",
            "ATR":           "#FFFBEB",
            "Bollinger %B":  "#F0F9FF",
            "Stochastic %K": "#FEF2F2",
            "ADX":           "#F0FDFA",
        }
        return (mapping_dark if dark else mapping_light).get(indicator, "#21242C" if dark else "#F3F4F6")

    def _redraw_block(self, node: BlockNode):
        """Delete all canvas items for a block and redraw."""
        self.canvas.delete(f"block_{node.node_id}")
        self.canvas.delete(f"port_in_{node.node_id}")
        self.canvas.delete(f"port_out_{node.node_id}")
        self._draw_block(node)
        self._redraw_wires()

    def _redraw_wires(self):
        self.canvas.delete("wire")
        for src_id, dst_id in self.wires:
            src = self._node_by_id(src_id)
            dst = self._node_by_id(dst_id)
            if src and dst:
                x1 = src.x + BLOCK_W
                y1 = src.y + BLOCK_H // 2
                x2 = dst.x
                y2 = dst.y + BLOCK_H // 2
                self.canvas.create_line(
                    x1, y1, x2, y2,
                    fill=get_color("primary"),
                    width=2,
                    arrow=tk.LAST,
                    smooth=True,
                    tags="wire",
                )

    def _node_by_id(self, node_id: int) -> Optional[BlockNode]:
        return next((n for n in self.nodes if n.node_id == node_id), None)

    def _node_at(self, cx: float, cy: float) -> Optional[BlockNode]:
        for node in self.nodes:
            if node.x <= cx <= node.x + BLOCK_W and node.y <= cy <= node.y + BLOCK_H:
                return node
        return None

    # ── Mouse event handlers ──────────────────────────────────────────────

    def _canvas_coords(self, event) -> Tuple[float, float]:
        """Convert screen event coords to canvas coords (accounting for scroll)."""
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        return cx, cy

    def _on_canvas_press(self, event):
        cx, cy = self._canvas_coords(event)
        node = self._node_at(cx, cy)
        if node:
            self._drag_node = node
            self._drag_start = (cx - node.x, cy - node.y)

    def _on_canvas_drag(self, event):
        if self._drag_node and self._drag_start:
            cx, cy = self._canvas_coords(event)
            nx = round((cx - self._drag_start[0]) / GRID) * GRID
            ny = round((cy - self._drag_start[1]) / GRID) * GRID
            nx = max(0, nx)
            ny = max(0, ny)
            self._drag_node.x = nx
            self._drag_node.y = ny
            self._redraw_block(self._drag_node)

    def _on_canvas_release(self, event):
        if self._drag_node:
            log_bus.log("rules_canvas",
                        f"Block {self._drag_node.node_id} moved to ({self._drag_node.x},{self._drag_node.y})")
        self._drag_node = None
        self._drag_start = None
        self._refresh_preview()

    def _on_canvas_double(self, event):
        cx, cy = self._canvas_coords(event)
        node = self._node_at(cx, cy)
        if node:
            self._edit_block(node)

    def _on_right_click(self, event):
        cx, cy = self._canvas_coords(event)
        node = self._node_at(cx, cy)

        menu = tk.Menu(self, tearoff=0,
                       bg=get_color("surface"), fg=get_color("text"),
                       activebackground=get_color("primary"),
                       activeforeground="#FFFFFF")
        if node:
            menu.add_command(label=f"✏️  Edit '{node.indicator}'",
                             command=lambda: self._edit_block(node))
            menu.add_separator()
            menu.add_command(label="🔗  Start wire from here",
                             command=lambda: self._start_wire(node))
            if self._pending_wire_src and self._pending_wire_src is not node:
                menu.add_command(label=f"➡️  Connect wire to here",
                                 command=lambda: self._finish_wire(node))
            menu.add_separator()
            menu.add_command(label="🗑  Delete block",
                             command=lambda: self._delete_block(node))
        else:
            menu.add_command(label="Cancel wire" if self._pending_wire_src else "⬜ Empty area",
                             command=lambda: self._cancel_wire())
        menu.tk_popup(event.x_root, event.y_root)

    # ── Wire management ───────────────────────────────────────────────────

    def _start_wire(self, src: BlockNode):
        self._pending_wire_src = src
        self.lbl_compile_status.configure(
            text=f"Wiring from {src.indicator}… right-click target block → 'Connect wire'.",
            text_color=COLORS["accent"],
        )

    def _finish_wire(self, dst: BlockNode):
        src = self._pending_wire_src
        if src is None:
            return
        wire = (src.node_id, dst.node_id)
        if wire not in self.wires:
            self.wires.append(wire)
            self._redraw_wires()
            log_bus.log("rules_canvas", f"Wire: {src.indicator} → {dst.indicator}")
        self._pending_wire_src = None
        self._refresh_preview()

    def _cancel_wire(self):
        self._pending_wire_src = None
        self.lbl_compile_status.configure(text="Wire cancelled.", text_color=COLORS["text_muted"])

    # ── Block edit / delete ───────────────────────────────────────────────

    def _edit_block(self, node: BlockNode):
        dlg = BlockEditorDialog(self, node)
        self.wait_window(dlg)
        if dlg.result:
            self._redraw_block(node)
            self._refresh_sidebar()
            self._refresh_preview()

    def _delete_block(self, node: BlockNode):
        self.nodes.remove(node)
        self.canvas.delete(f"block_{node.node_id}")
        self.canvas.delete(f"port_in_{node.node_id}")
        self.canvas.delete(f"port_out_{node.node_id}")
        # Remove connected wires
        self.wires = [w for w in self.wires
                      if w[0] != node.node_id and w[1] != node.node_id]
        self._redraw_wires()
        self._refresh_sidebar()
        self._refresh_preview()

    # ── Compile ───────────────────────────────────────────────────────────

    def _compile_to_model(self):
        if not self.nodes:
            messagebox.showwarning("Empty Canvas", "Add at least one indicator block first.")
            return

        predictor = self.compiler.compile_to_indicator_predictor(self.nodes, self.wires)
        if predictor is None:
            messagebox.showerror("Compile Error", "Failed to compile rule blocks.")
            return

        app_state.set_trained_model(predictor)
        rule_str = self.compiler.compile_to_rule_string(self.nodes, self.wires)

        self.lbl_compile_status.configure(
            text=f"✅ Compiled! IndicatorPredictor set as active model.\n{rule_str[:120]}",
            text_color=COLORS["success"],
        )
        log_bus.log("rules_canvas",
                    f"Compiled {len(self.nodes)} blocks → IndicatorPredictor. Rule: {rule_str}")
        messagebox.showinfo(
            "Compiled",
            f"Rule compiled successfully!\n\nActive model set to IndicatorPredictor.\n\nRule:\n{rule_str}",
        )

    # ── Export / Clear ────────────────────────────────────────────────────

    def _export_json(self):
        payload = {
            "nodes": [n.to_dict() for n in self.nodes],
            "wires": self.wires,
        }
        json_str = json.dumps(payload, indent=2)
        # Show in preview textbox
        self.txt_preview.delete("1.0", "end")
        self.txt_preview.insert("end", json_str)
        log_bus.log("rules_canvas", f"Exported {len(self.nodes)} blocks to JSON preview.")

    def _clear_canvas(self):
        if self.nodes and not messagebox.askyesno("Clear Canvas",
                                                   "Remove all blocks and wires?"):
            return
        self.canvas.delete("block")
        self.canvas.delete("port")
        self.canvas.delete("wire")
        self.nodes.clear()
        self.wires.clear()
        self._pending_wire_src = None
        self._refresh_sidebar()
        self._refresh_preview()

    # ── Sidebar refresh ───────────────────────────────────────────────────

    def _refresh_sidebar(self):
        for w in self.block_list_frame.winfo_children():
            w.destroy()

        self.lbl_block_count.configure(
            text=f"{len(self.nodes)} block(s), {len(self.wires)} wire(s)"
        )

        for node in self.nodes:
            row = ctk.CTkFrame(self.block_list_frame, fg_color=COLORS["surface"])
            row.pack(fill="x", pady=1)
            ctk.CTkLabel(row, text=f"#{node.node_id} {node.indicator}",
                         font=FONTS["small"], text_color=COLORS["text"]).pack(side="left", padx=4)
            ctk.CTkLabel(row, text=f"{node.operator}{node.threshold}",
                         font=FONTS["small"], text_color=COLORS["accent"]).pack(side="right", padx=4)

    def _refresh_preview(self):
        rule_str = self.compiler.compile_to_rule_string(self.nodes, self.wires)
        self.txt_preview.delete("1.0", "end")
        self.txt_preview.insert("end", rule_str)
        self._refresh_sidebar()
