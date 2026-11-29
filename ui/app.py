"""
Main Application Window.
Clean iOS / Meta aesthetic:
- Minimalist, distraction-free navigation bar (no promotional branding)
- Light theme by default with seamless Dark Mode toggle
- Informative tooltips on every control and metric
- Tabbed workspace with full state synchronization
"""

import sys
import threading
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk

from core.logging import log_bus, LogLevel
from core.project.preset import preset_manager
from core.project.runner import PipelineRunner
from ui.state import app_state
from ui.tabs.data_tab import DataTab
from ui.tabs.dataset_tab import DatasetTab
from ui.tabs.experiments_tab import ExperimentsTab
from ui.tabs.features_tab import FeaturesTab
from ui.tabs.labels_tab import LabelsTab
from ui.tabs.live_tab import LiveTab
from ui.tabs.logs_tab import LogsTab
from ui.tabs.model_tab import ModelTab
from ui.tabs.rules_tab import RulesTab
from ui.tabs.settings_tab import SettingsTab
from ui.tabs.test_tab import TestTab
from ui.theme import COLORS, FONTS, apply_theme, set_appearance, is_dark_mode
from ui.tooltip import add_tooltip


class StrategyFinderApp(ctk.CTk):
    """Main Application Shell."""

    def __init__(self):
        super().__init__()
        apply_theme()

        self.title("Strategy Finder")
        self.geometry("1280x840")
        self.minsize(1080, 720)
        self.configure(fg_color=COLORS["bg"])

        self._build_header()
        self._build_tabs()
        self._build_status_bar()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        app_state.add_listener(self._on_state_change)
        log_bus.log("ui", "Application initialized with clean theme.")

    def _on_close(self):
        """Clean shutdown handler preventing trailing Tcl callback warnings."""
        try:
            self.withdraw()
            self.quit()
            self.destroy()
        except Exception:
            pass

    def _build_header(self):
        """Clean top navigation bar (iOS / Meta style)."""
        header = ctk.CTkFrame(
            self,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=0,
            height=50,
        )
        header.pack(fill="x", padx=0, pady=(0, 6))
        header.pack_propagate(False)

        # Left: Active Instrument Pill
        left_box = ctk.CTkFrame(header, fg_color="transparent")
        left_box.pack(side="left", padx=16, pady=8)

        self.badge_preset = ctk.CTkLabel(
            left_box,
            text=f"{app_state.preset.symbol} · {app_state.preset.default_timeframe}",
            font=FONTS["header"],
            text_color=COLORS["primary"],
            fg_color=COLORS["badge_bg"],
            corner_radius=6,
            padx=12,
            pady=4,
        )
        self.badge_preset.pack(side="left")
        add_tooltip(
            self.badge_preset,
            "Active instrument preset: loads standard contract sizing, tick values, session hours, and default feature parameters.",
            title="Instrument Preset",
        )

        self.lbl_pipeline_status = ctk.CTkLabel(
            left_box,
            text="Ready",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.lbl_pipeline_status.pack(side="left", padx=12)

        # Right: Appearance Mode Switch & Run Pipeline Button
        right_box = ctk.CTkFrame(header, fg_color="transparent")
        right_box.pack(side="right", padx=16, pady=8)

        # Run Full Pipeline Button
        self.btn_run_pipeline = ctk.CTkButton(
            right_box,
            text="Run Pipeline",
            font=FONTS["small_bold"],
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            corner_radius=6,
            height=30,
            command=self._run_full_preset_pipeline,
        )
        self.btn_run_pipeline.pack(side="right", padx=(8, 0))
        add_tooltip(
            self.btn_run_pipeline,
            "Runs the complete pipeline end-to-end: fetches data, calculates features, labels bars, trains model, and executes out-of-sample backtest.",
            title="Execute Pipeline",
        )

        # Dark Mode Switch
        self.switch_dark = ctk.CTkSwitch(
            right_box,
            text="Dark Mode",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
            command=self._toggle_dark_mode,
            onvalue=1,
            offvalue=0,
            width=40,
            height=20,
        )
        self.switch_dark.pack(side="right", padx=12)
        if is_dark_mode():
            self.switch_dark.select()
        else:
            self.switch_dark.deselect()
        add_tooltip(
            self.switch_dark,
            "Toggle between clean Light theme (white surfaces) and Dark mode.",
            title="Appearance Mode",
        )

    def _toggle_dark_mode(self):
        new_mode = "Dark" if self.switch_dark.get() == 1 else "Light"
        set_appearance(new_mode)
        # Update tabview background and refresh high-contrast tab labels
        self.configure(fg_color=COLORS["bg"])
        tab_font = ctk.CTkFont(family="Segoe UI", size=11, weight="bold")
        curr = self.tabview.get()
        if hasattr(self, "tabview") and hasattr(self.tabview, "_segmented_button"):
            for name, btn in self.tabview._segmented_button._buttons_dict.items():
                if name == curr:
                    btn.configure(text_color="#FFFFFF", font=tab_font)
                else:
                    btn.configure(text_color=COLORS["text"], font=tab_font)

    def _build_tabs(self):
        self.tabview = ctk.CTkTabview(
            self,
            fg_color=COLORS["surface"],
            segmented_button_fg_color=COLORS["surface_variant"],
            segmented_button_selected_color=COLORS["primary"],
            segmented_button_selected_hover_color=COLORS["primary_hover"],
            segmented_button_unselected_color=COLORS["surface_variant"],
            segmented_button_unselected_hover_color=COLORS["border"],
            corner_radius=8,
            border_width=1,
            border_color=COLORS["border"],
        )
        self.tabview.pack(fill="both", expand=True, padx=12, pady=(0, 6))

        tab_names = [
            "Data",
            "Features",
            "Rules",
            "Labels",
            "Dataset",
            "Model",
            "Test",
            "Live",
            "Experiments",
            "Logs",
            "Settings",
        ]

        self.tabs = {}
        for name in tab_names:
            self.tabview.add(name)

        self.tabs["Data"] = DataTab(self.tabview.tab("Data"))
        self.tabs["Data"].pack(fill="both", expand=True)

        self.tabs["Features"] = FeaturesTab(self.tabview.tab("Features"))
        self.tabs["Features"].pack(fill="both", expand=True)

        self.tabs["Rules"] = RulesTab(self.tabview.tab("Rules"))
        self.tabs["Rules"].pack(fill="both", expand=True)

        self.tabs["Labels"] = LabelsTab(self.tabview.tab("Labels"))
        self.tabs["Labels"].pack(fill="both", expand=True)

        self.tabs["Dataset"] = DatasetTab(self.tabview.tab("Dataset"))
        self.tabs["Dataset"].pack(fill="both", expand=True)

        self.tabs["Model"] = ModelTab(self.tabview.tab("Model"))
        self.tabs["Model"].pack(fill="both", expand=True)

        self.tabs["Test"] = TestTab(self.tabview.tab("Test"))
        self.tabs["Test"].pack(fill="both", expand=True)

        self.tabs["Live"] = LiveTab(self.tabview.tab("Live"))
        self.tabs["Live"].pack(fill="both", expand=True)

        self.tabs["Experiments"] = ExperimentsTab(self.tabview.tab("Experiments"))
        self.tabs["Experiments"].pack(fill="both", expand=True)

        self.tabs["Logs"] = LogsTab(self.tabview.tab("Logs"))
        self.tabs["Logs"].pack(fill="both", expand=True)

        self.tabs["Settings"] = SettingsTab(self.tabview.tab("Settings"))
        self.tabs["Settings"].pack(fill="both", expand=True)

        # Enhance tab button visibility with bold font and high-contrast text
        seg = self.tabview._segmented_button
        tab_font = ctk.CTkFont(family="Segoe UI", size=11, weight="bold")
        seg.configure(font=tab_font)

        orig_select = seg._select_button_by_value
        orig_unselect = seg._unselect_button_by_value

        def _custom_select(val):
            orig_select(val)
            if val in seg._buttons_dict:
                seg._buttons_dict[val].configure(text_color="#FFFFFF", font=tab_font)

        def _custom_unselect(val):
            orig_unselect(val)
            if val in seg._buttons_dict:
                seg._buttons_dict[val].configure(text_color=COLORS["text"], font=tab_font)

        seg._select_button_by_value = _custom_select
        seg._unselect_button_by_value = _custom_unselect

        # Initialize current state
        curr = self.tabview.get()
        for name, btn in seg._buttons_dict.items():
            if name == curr:
                btn.configure(text_color="#FFFFFF", font=tab_font)
            else:
                btn.configure(text_color=COLORS["text"], font=tab_font)

    def _build_status_bar(self):
        status_bar = ctk.CTkFrame(
            self,
            fg_color=COLORS["surface"],
            border_color=COLORS["border"],
            border_width=1,
            corner_radius=0,
            height=26,
        )
        status_bar.pack(fill="x", padx=0, pady=0)
        status_bar.pack_propagate(False)

        self.status_data = ctk.CTkLabel(
            status_bar,
            text="Data: None",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.status_data.pack(side="left", padx=16)
        add_tooltip(self.status_data, "Number of raw OHLCV bars loaded in active memory.", title="Market Data Status")

        self.status_dataset = ctk.CTkLabel(
            status_bar,
            text="Dataset: Not Built",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.status_dataset.pack(side="left", padx=16)
        add_tooltip(self.status_dataset, "Status and hash of the aligned feature+label matrix with temporal splits.", title="Dataset Status")

        self.status_model = ctk.CTkLabel(
            status_bar,
            text="Model: Untrained",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.status_model.pack(side="left", padx=16)
        add_tooltip(self.status_model, "Currently loaded machine learning model or rule predictor.", title="Model State")

        self.status_cache = ctk.CTkLabel(
            status_bar,
            text="Cache: Ready",
            font=FONTS["small"],
            text_color=COLORS["text_muted"],
        )
        self.status_cache.pack(side="right", padx=16)
        add_tooltip(self.status_cache, "In-memory LRU cache status for zero-delay repeated backtesting.", title="Memory Cache")

    def _on_state_change(self, event_type: str, data):
        if event_type == "data_changed" and data is not None:
            self.status_data.configure(text=f"Data: {len(data):,} bars")
        elif event_type == "dataset_built" and data is not None:
            self.status_dataset.configure(text=f"Dataset: Ready ({len(data.splits.X_train):,} train bars)")
        elif event_type == "model_trained" and data is not None:
            self.status_model.configure(text=f"Model: {data.__class__.__name__}")
        elif event_type == "preset_changed" and data is not None:
            self.badge_preset.configure(text=f"{data.symbol} · {data.default_timeframe}")

    def _run_full_preset_pipeline(self):
        """Execute full end-to-end pipeline in a background thread."""
        self.btn_run_pipeline.configure(state="disabled", text="Running...")
        self.lbl_pipeline_status.configure(text="Processing...", text_color=COLORS["primary"])
        log_bus.log("ui", "Starting full preset pipeline execution...")
        thread = threading.Thread(target=self._worker_preset_pipeline, daemon=True)
        thread.start()

    def _worker_preset_pipeline(self):
        try:
            runner = PipelineRunner(app_state.storage)
            res = runner.run_from_preset(app_state.preset)

            app_state.set_raw_df(res.dataset.full_labeled_df)
            app_state.set_prepared_dataset(res.dataset)
            app_state.set_trained_model(res.model)
            app_state.set_backtest_result(res.backtest)

            self.after(0, self._on_pipeline_success)
        except Exception as e:
            self.after(0, lambda: self._on_pipeline_failure(str(e)))

    def _on_pipeline_success(self):
        self.btn_run_pipeline.configure(state="normal", text="Run Pipeline")
        self.lbl_pipeline_status.configure(text="Completed", text_color=COLORS["success"])
        self.tabview.set("Test")
        try:
            self.tabs["Test"]._run_backtest()
        except Exception as exc:
            log_bus.log("ui", f"Auto-backtest after pipeline raised: {exc}", LogLevel.WARNING)
        messagebox.showinfo("Pipeline Complete", "The strategy pipeline finished successfully.\nOut-of-sample test results are now visible.")

    def _on_pipeline_failure(self, err_msg: str):
        self.btn_run_pipeline.configure(state="normal", text="Run Pipeline")
        self.lbl_pipeline_status.configure(text="Error", text_color=COLORS["danger"])
        messagebox.showerror("Pipeline Execution Error", f"Execution failed:\n{err_msg}")


def main():
    app = StrategyFinderApp()
    try:
        app.mainloop()
    except (KeyboardInterrupt, SystemExit):
        pass
    except Exception:
        pass


if __name__ == "__main__":
    main()
