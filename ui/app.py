"""
Strategy Finder - Main CustomTkinter Application.
Thin UI shell on top of the headless core package.
Tabs:
Data | Features | Rules | Labels | Dataset | Model | Test | Experiments | Logs | Settings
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
from ui.tabs.logs_tab import LogsTab
from ui.tabs.model_tab import ModelTab
from ui.tabs.settings_tab import SettingsTab
from ui.tabs.test_tab import TestTab
from ui.tabs.rules_tab import RulesTab
from ui.theme import COLORS, FONTS, apply_theme


class StrategyFinderApp(ctk.CTk):
    """Main Application Window."""

    def __init__(self):
        super().__init__()
        apply_theme()

        self.title("Strategy Finder - Quantitative Trading Strategy Discovery Engine (XAU-ML)")
        self.geometry("1240x820")
        self.minsize(1050, 700)
        self.configure(fg_color=COLORS["bg_dark"])

        self._build_header()
        self._build_tabs()
        self._build_status_bar()

        app_state.add_listener(self._on_state_change)
        log_bus.log("ui", "Strategy Finder desktop UI initialized successfully")

    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=COLORS["surface"], height=55)
        header.pack(fill="x", padx=10, pady=(10, 5))
        header.pack_propagate(False)

        # App Brand
        brand_frame = ctk.CTkFrame(header, fg_color="transparent")
        brand_frame.pack(side="left", padx=15, pady=8)

        lbl_logo = ctk.CTkLabel(brand_frame, text="⚡ STRATEGY FINDER", font=FONTS["title"], text_color=COLORS["accent"])
        lbl_logo.pack(side="left")

        lbl_sub = ctk.CTkLabel(brand_frame, text=" | XAUUSD Discovery Engine", font=FONTS["body"], text_color=COLORS["text_muted"])
        lbl_sub.pack(side="left", padx=5)

        # One-Click "New Project from Preset"
        btn_preset_run = ctk.CTkButton(
            header,
            text="⚡ Run Full Preset Pipeline (End-to-End)",
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=FONTS["body_bold"],
            command=self._run_full_preset_pipeline,
        )
        btn_preset_run.pack(side="right", padx=15, pady=8)

        # Active Preset Badge
        self.lbl_active_preset = ctk.CTkLabel(
            header,
            text=f"Active Preset: {app_state.preset.symbol} ({app_state.preset.default_timeframe})",
            font=FONTS["body_bold"],
            text_color=COLORS["primary"],
        )
        self.lbl_active_preset.pack(side="right", padx=15, pady=8)

    def _build_tabs(self):
        # Tab View
        self.tabview = ctk.CTkTabview(self, fg_color=COLORS["surface"], segmented_button_fg_color=COLORS["surface_variant"])
        self.tabview.pack(fill="both", expand=True, padx=10, pady=5)

        # Add 10 Required Tabs in strict order
        tab_names = [
            "Data",
            "Features",
            "Rules",
            "Labels",
            "Dataset",
            "Model",
            "Test",
            "Experiments",
            "Logs",
            "Settings",
        ]

        self.tabs = {}
        for name in tab_names:
            self.tabview.add(name)

        # Instantiate each tab frame inside its respective tab container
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

        self.tabs["Experiments"] = ExperimentsTab(self.tabview.tab("Experiments"))
        self.tabs["Experiments"].pack(fill="both", expand=True)

        self.tabs["Logs"] = LogsTab(self.tabview.tab("Logs"))
        self.tabs["Logs"].pack(fill="both", expand=True)

        self.tabs["Settings"] = SettingsTab(self.tabview.tab("Settings"))
        self.tabs["Settings"].pack(fill="both", expand=True)

    def _build_status_bar(self):
        status_bar = ctk.CTkFrame(self, fg_color=COLORS["surface_variant"], height=28)
        status_bar.pack(fill="x", padx=10, pady=(2, 8))
        status_bar.pack_propagate(False)

        self.status_data = ctk.CTkLabel(status_bar, text="Data: None", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.status_data.pack(side="left", padx=15)

        self.status_dataset = ctk.CTkLabel(status_bar, text="Dataset: Not Built", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.status_dataset.pack(side="left", padx=15)

        self.status_model = ctk.CTkLabel(status_bar, text="Model: Untrained", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.status_model.pack(side="left", padx=15)

        self.status_cache = ctk.CTkLabel(status_bar, text="Cache: Ready", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.status_cache.pack(side="right", padx=15)

    def _on_state_change(self, event_type: str, data):
        if event_type == "data_changed" and data is not None:
            self.status_data.configure(text=f"Data: {len(data):,} bars loaded")
        elif event_type == "dataset_built" and data is not None:
            self.status_dataset.configure(text=f"Dataset: Hash {data.config_hash} ({len(data.splits.X_train):,} train bars)")
        elif event_type == "model_trained" and data is not None:
            self.status_model.configure(text=f"Model: {data.__class__.__name__} Trained")
        elif event_type == "preset_changed" and data is not None:
            self.lbl_active_preset.configure(text=f"Active Preset: {data.symbol} ({data.default_timeframe})")

    def _run_full_preset_pipeline(self):
        """Execute full end-to-end pipeline in background thread and jump to Test tab."""
        log_bus.log("ui", "Starting full preset pipeline execution from UI...")
        thread = threading.Thread(target=self._worker_preset_pipeline, daemon=True)
        thread.start()

    def _worker_preset_pipeline(self):
        try:
            runner = PipelineRunner(app_state.storage)
            res = runner.run_from_preset(app_state.preset)

            # Update AppState
            app_state.set_raw_df(res.dataset.full_labeled_df)
            app_state.set_prepared_dataset(res.dataset)
            app_state.set_trained_model(res.model)
            app_state.set_backtest_result(res.backtest)

            self.after(0, self._on_pipeline_success)
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Pipeline Run Failed", str(e)))

    def _on_pipeline_success(self):
        # Refresh tabs
        self.tabview.set("Test")
        try:
            self.tabs["Test"]._run_backtest()
        except Exception as exc:
            log_bus.log("ui", f"Auto-backtest after pipeline raised: {exc}", LogLevel.WARNING)
        messagebox.showinfo("Pipeline Success", "Full Strategy Pipeline executed successfully!\nViewing Out-of-Sample results.")


def main():
    app = StrategyFinderApp()
    app.mainloop()


if __name__ == "__main__":
    main()
