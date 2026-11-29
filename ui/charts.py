"""
Embedded Matplotlib Charts for CustomTkinter.
Renders dark-themed quantitative finance visuals:
- Equity curves with underwater drawdown areas
- Feature distribution histograms and KDE
- Correlation heatmaps
- Walk-forward folds comparison
- Multi-experiment overlaid curves
"""

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pandas as pd

from ui.theme import COLORS


def set_dark_style(fig, ax):
    """Apply unified dark styling to matplotlib figure and axes."""
    fig.patch.set_facecolor(COLORS["surface"])
    ax.set_facecolor(COLORS["surface_variant"])
    ax.tick_params(colors=COLORS["text_muted"], labelsize=8)
    ax.xaxis.label.set_color(COLORS["text"])
    ax.yaxis.label.set_color(COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color(COLORS["border"])
    ax.grid(True, linestyle="--", alpha=0.2, color=COLORS["border"])


class EmbeddedChart:
    """Helper to embed and update Matplotlib figures on CustomTkinter frames."""

    def __init__(self, parent_widget, figsize=(6, 3.2), dpi=100):
        self.parent = parent_widget
        self.fig, self.ax = plt.subplots(figsize=figsize, dpi=dpi)
        set_dark_style(self.fig, self.ax)
        self.fig.tight_layout(pad=2.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_widget)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def clear(self):
        self.ax.clear()
        set_dark_style(self.fig, self.ax)

    def draw(self):
        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

    def plot_equity_curve(self, equity_curve: list):
        self.clear()
        if not equity_curve:
            self.ax.text(0.5, 0.5, "No Trades Executed", color=COLORS["text_muted"], ha="center", va="center")
            self.draw()
            return

        eq = np.array(equity_curve)
        x = np.arange(len(eq))

        # Main equity line
        line_color = COLORS["accent"] if eq[-1] >= eq[0] else COLORS["danger"]
        self.ax.plot(x, eq, color=line_color, linewidth=2, label="Out-of-Sample Equity")

        # Peak and drawdown fill
        peak = np.maximum.accumulate(eq)
        self.ax.fill_between(x, eq, peak, color=COLORS["danger"], alpha=0.25, label="Drawdown Area")

        self.ax.set_title("Strategy Equity Curve & Drawdown", color=COLORS["text"], fontsize=10, fontweight="bold")
        self.ax.set_xlabel("Trades / Events", fontsize=9)
        self.ax.set_ylabel("Account Balance ($)", fontsize=9)
        self.ax.legend(facecolor=COLORS["surface_variant"], edgecolor=COLORS["border"], labelcolor=COLORS["text"], fontsize=8)
        self.draw()

    def plot_feature_distribution(self, series: pd.Series, feature_name: str):
        self.clear()
        data = series.dropna().values
        if len(data) == 0:
            self.ax.text(0.5, 0.5, "No Data", color=COLORS["text_muted"], ha="center", va="center")
            self.draw()
            return

        self.ax.hist(data, bins=35, color=COLORS["primary"], alpha=0.75, edgecolor=COLORS["surface"])
        self.ax.set_title(f"Distribution: {feature_name}", color=COLORS["text"], fontsize=10, fontweight="bold")
        self.ax.set_xlabel("Value", fontsize=9)
        self.ax.set_ylabel("Frequency", fontsize=9)
        self.draw()

    def plot_correlation_heatmap(self, corr_matrix: pd.DataFrame):
        self.clear()
        cols = list(corr_matrix.columns)
        n = len(cols)
        if n == 0:
            self.draw()
            return

        im = self.ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
        self.ax.set_xticks(range(n))
        self.ax.set_yticks(range(n))
        self.ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
        self.ax.set_yticklabels(cols, fontsize=7)
        self.ax.set_title("Feature Correlation Matrix", color=COLORS["text"], fontsize=10, fontweight="bold")
        self.draw()

    def plot_walk_forward_folds(self, fold_results: list):
        self.clear()
        if not fold_results:
            self.draw()
            return

        indices = np.arange(len(fold_results))
        width = 0.35

        tr_sharpes = [f.train_sharpe for f in fold_results]
        te_sharpes = [f.test_sharpe for f in fold_results]

        self.ax.bar(indices - width/2, tr_sharpes, width, label="In-Sample Sharpe", color=COLORS["primary"])
        self.ax.bar(indices + width/2, te_sharpes, width, label="Out-of-Sample Sharpe", color=COLORS["accent"])

        self.ax.set_xticks(indices)
        self.ax.set_xticklabels([f"Fold {f.fold_index}" for f in fold_results], fontsize=8)
        self.ax.set_title("Walk-Forward Efficiency per Fold", color=COLORS["text"], fontsize=10, fontweight="bold")
        self.ax.set_ylabel("Sharpe Ratio", fontsize=9)
        self.ax.legend(facecolor=COLORS["surface_variant"], edgecolor=COLORS["border"], labelcolor=COLORS["text"], fontsize=8)
        self.draw()
