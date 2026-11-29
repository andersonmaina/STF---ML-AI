"""
Model Training Tab.
Provides:
- Model selector: Random Forest, Logistic Regression, Indicator as Predictor
- Hyperparameter form
- Non-blocking background training thread with live progress and cancel
- Model evaluation metrics: Accuracy, Precision, Recall, F1, Confusion Matrix
- Feature Importance ranking table
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox
import customtkinter as ctk
import pandas as pd

from core.config import ModelConfig
from core.logging import log_bus, LogLevel
from core.models.baseline import RandomForestModel, LogisticRegressionModel
from core.models.indicator_predictor import IndicatorPredictor
from core.models.registry import model_registry
from ui.state import app_state
from ui.theme import COLORS, FONTS


class ModelTab(ctk.CTkFrame):
    """Tab for training ML models and configuring indicator predictors without UI freezing."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._training_thread = None
        self._cancel_flag = False
        self._build_ui()

    def _build_ui(self):
        # Header toolbar
        toolbar = ctk.CTkFrame(self, fg_color=COLORS["surface"])
        toolbar.pack(fill="x", padx=10, pady=(10, 5))

        title = ctk.CTkLabel(toolbar, text="Model Training & Evaluation", font=FONTS["title"], text_color=COLORS["text"])
        title.pack(side="left", padx=15, pady=10)

        self.btn_train = ctk.CTkButton(
            toolbar,
            text="Train Model (Background)",
            fg_color=COLORS["primary"],
            hover_color=COLORS["primary_hover"],
            font=FONTS["body_bold"],
            command=self._start_training,
        )
        self.btn_train.pack(side="right", padx=15, pady=10)

        self.btn_cancel = ctk.CTkButton(
            toolbar,
            text="Cancel",
            fg_color=COLORS["danger"],
            state="disabled",
            command=self._cancel_training,
        )
        self.btn_cancel.pack(side="right", padx=5, pady=10)

        # Main Split
        split = ctk.CTkFrame(self, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=5)

        # Left Column: Model Parameters Form
        left_col = ctk.CTkFrame(split, fg_color=COLORS["surface"], width=420)
        left_col.pack(side="left", fill="both", padx=(0, 5), pady=5)
        left_col.pack_propagate(False)

        ctk.CTkLabel(left_col, text="Model Architecture", font=FONTS["header"], text_color=COLORS["accent"]).pack(anchor="w", padx=15, pady=(10, 5))

        # Model Type Combo
        self.model_type_var = ctk.StringVar(value="random_forest")
        combo_type = ctk.CTkComboBox(
            left_col,
            values=["random_forest", "xgboost", "lightgbm", "mlp", "logistic_regression", "indicator_rule"],
            variable=self.model_type_var,
            command=self._on_model_type_change,
        )
        combo_type.pack(fill="x", padx=15, pady=5)

        # Random Forest Params Frame
        self.rf_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])
        self.rf_frame.pack(fill="x", padx=15, pady=10)

        ctk.CTkLabel(self.rf_frame, text="Trees (n_estimators):").grid(row=0, column=0, sticky="w", padx=10, pady=5)
        self.entry_trees = ctk.CTkEntry(self.rf_frame, width=80)
        self.entry_trees.insert(0, "100")
        self.entry_trees.grid(row=0, column=1, sticky="w", padx=10, pady=5)

        ctk.CTkLabel(self.rf_frame, text="Max Depth:").grid(row=1, column=0, sticky="w", padx=10, pady=5)
        self.entry_depth = ctk.CTkEntry(self.rf_frame, width=80)
        self.entry_depth.insert(0, "5")
        self.entry_depth.grid(row=1, column=1, sticky="w", padx=10, pady=5)

        # Indicator as Predictor Frame (hidden by default)
        self.ind_frame = ctk.CTkFrame(left_col, fg_color=COLORS["surface_variant"])

        ctk.CTkLabel(self.ind_frame, text="Indicator Rule Direct Signal", font=FONTS["body_bold"]).grid(row=0, column=0, columnspan=2, padx=10, pady=5, sticky="w")
        ctk.CTkLabel(self.ind_frame, text="Feature:").grid(row=1, column=0, sticky="w", padx=10, pady=4)
        self.entry_ind_feat = ctk.CTkEntry(self.ind_frame, width=120)
        self.entry_ind_feat.insert(0, "rsi")
        self.entry_ind_feat.grid(row=1, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(self.ind_frame, text="Operator:").grid(row=2, column=0, sticky="w", padx=10, pady=4)
        self.combo_ind_op = ctk.CTkComboBox(self.ind_frame, values=["<", "<=", ">", ">="], width=120)
        self.combo_ind_op.set("<")
        self.combo_ind_op.grid(row=2, column=1, sticky="w", padx=10, pady=4)

        ctk.CTkLabel(self.ind_frame, text="Threshold:").grid(row=3, column=0, sticky="w", padx=10, pady=4)
        self.entry_ind_th = ctk.CTkEntry(self.ind_frame, width=120)
        self.entry_ind_th.insert(0, "30.0")
        self.entry_ind_th.grid(row=3, column=1, sticky="w", padx=10, pady=4)

        # Progress / Training status
        self.lbl_progress = ctk.CTkLabel(left_col, text="Ready to train.", font=FONTS["small"], text_color=COLORS["text_muted"])
        self.lbl_progress.pack(anchor="w", padx=15, pady=(15, 5))

        self.progress_bar = ctk.CTkProgressBar(left_col)
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", padx=15, pady=5)

        # Right Column: Metrics & Feature Importance Table
        right_col = ctk.CTkFrame(split, fg_color=COLORS["surface"])
        right_col.pack(side="right", fill="both", expand=True, padx=(5, 0), pady=5)

        ctk.CTkLabel(right_col, text="Model Performance & Feature Importance", font=FONTS["header"], text_color=COLORS["text"]).pack(anchor="w", padx=15, pady=(10, 5))

        # Metrics Cards
        metrics_frame = ctk.CTkFrame(right_col, fg_color="transparent")
        metrics_frame.pack(fill="x", padx=10, pady=5)

        self.card_acc = self._create_card(metrics_frame, "Accuracy", "0.0%")
        self.card_acc.pack(side="left", fill="x", expand=True, padx=4)

        self.card_prec = self._create_card(metrics_frame, "Precision", "0.0%")
        self.card_prec.pack(side="left", fill="x", expand=True, padx=4)

        self.card_rec = self._create_card(metrics_frame, "Recall", "0.0%")
        self.card_rec.pack(side="left", fill="x", expand=True, padx=4)

        self.card_f1 = self._create_card(metrics_frame, "F1-Score", "0.0%")
        self.card_f1.pack(side="left", fill="x", expand=True, padx=4)

        # Feature Importance Table
        ctk.CTkLabel(right_col, text="Feature Importance Ranking", font=FONTS["body_bold"]).pack(anchor="w", padx=15, pady=(10, 2))

        table_frame = ctk.CTkFrame(right_col, fg_color=COLORS["surface_variant"])
        table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.tree = ttk.Treeview(table_frame, columns=("Rank", "Feature", "Importance Score"), show="headings")
        self.tree.heading("Rank", text="Rank")
        self.tree.heading("Feature", text="Feature Name")
        self.tree.heading("Importance Score", text="Relative Importance")
        self.tree.column("Rank", width=60, anchor="center")
        self.tree.column("Feature", width=220)
        self.tree.column("Importance Score", width=140, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=5, pady=5)

    def _create_card(self, parent, title: str, val: str):
        card = ctk.CTkFrame(parent, fg_color=COLORS["surface_variant"])
        ctk.CTkLabel(card, text=title, font=FONTS["small"], text_color=COLORS["text_muted"]).pack(pady=(6, 1))
        lbl = ctk.CTkLabel(card, text=val, font=FONTS["header"], text_color=COLORS["accent"])
        lbl.pack(pady=(0, 6))
        card.lbl_val = lbl
        return card

    def _on_model_type_change(self, val):
        if val == "indicator_rule":
            self.rf_frame.pack_forget()
            self.ind_frame.pack(fill="x", padx=15, pady=10)
        else:
            self.ind_frame.pack_forget()
            self.rf_frame.pack(fill="x", padx=15, pady=10)

    def _start_training(self):
        dataset = app_state.prepared_dataset
        if dataset is None:
            messagebox.showwarning("Notice", "Please build a dataset in the Dataset tab first.")
            return

        self._cancel_flag = False
        self.btn_train.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.lbl_progress.configure(text="Training in background thread...", text_color=COLORS["accent"])
        self.progress_bar.set(0.3)

        self._training_thread = threading.Thread(target=self._run_training_worker, daemon=True)
        self._training_thread.start()

    def _cancel_training(self):
        self._cancel_flag = True
        self.lbl_progress.configure(text="Cancelling training...", text_color=COLORS["danger"])

    def _run_training_worker(self):
        dataset = app_state.prepared_dataset
        model_type = self.model_type_var.get()

        try:
            if model_type == "random_forest":
                n_trees = int(self.entry_trees.get())
                max_d = int(self.entry_depth.get())
                cfg = ModelConfig(model_type="random_forest", params={"n_estimators": n_trees, "max_depth": max_d, "random_state": 42})
                model = model_registry.create(cfg)
            elif model_type == "xgboost":
                n_trees = int(self.entry_trees.get())
                max_d = int(self.entry_depth.get())
                cfg = ModelConfig(model_type="xgboost", params={"n_estimators": n_trees, "max_depth": max_d, "random_state": 42})
                model = model_registry.create(cfg)
            elif model_type == "lightgbm":
                n_trees = int(self.entry_trees.get())
                max_d = int(self.entry_depth.get())
                cfg = ModelConfig(model_type="lightgbm", params={"n_estimators": n_trees, "max_depth": max_d, "random_state": 42})
                model = model_registry.create(cfg)
            elif model_type == "mlp":
                cfg = ModelConfig(model_type="mlp", params={"hidden_layer_sizes": (64, 32), "max_iter": 200, "random_state": 42})
                model = model_registry.create(cfg)
            elif model_type == "logistic_regression":
                cfg = ModelConfig(model_type="logistic_regression", params={"C": 1.0, "random_state": 42})
                model = model_registry.create(cfg)
            else:
                feat = self.entry_ind_feat.get()
                op = self.combo_ind_op.get()
                th = float(self.entry_ind_th.get())
                cfg = ModelConfig(model_type="indicator_rule", params={"feature_name": feat, "operator_str": op, "threshold": th})
                model = model_registry.create(cfg)

            if self._cancel_flag:
                return

            self.progress_bar.set(0.6)
            model.fit(dataset.splits.X_train, dataset.splits.y_train)

            if self._cancel_flag:
                return

            self.progress_bar.set(0.9)
            app_state.set_trained_model(model)

            # Evaluate on validation or test set
            eval_X = dataset.splits.X_val if dataset.splits.X_val is not None else dataset.splits.X_test
            eval_y = dataset.splits.y_val if dataset.splits.y_val is not None else dataset.splits.y_test

            if hasattr(model, "evaluate"):
                metrics = model.evaluate(eval_X, eval_y)
            else:
                preds = model.predict(eval_X)
                acc = float((preds == eval_y.values).mean())
                importance = model.get_feature_importance()
                from core.models.base import ModelMetrics
                metrics = ModelMetrics(accuracy=acc, feature_importance=importance)

            self.after(0, lambda: self._on_training_finished(metrics))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Training Error", f"Model training failed: {e}"))
            self.after(0, lambda: self.lbl_progress.configure(text=f"Failed: {e}", text_color=COLORS["danger"]))
        finally:
            self.after(0, self._reset_buttons)

    def _on_training_finished(self, metrics):
        self.progress_bar.set(1.0)
        self.lbl_progress.configure(text="Training successfully completed!", text_color=COLORS["success"])

        self.card_acc.lbl_val.configure(text=f"{metrics.accuracy*100:.1f}%")
        self.card_prec.lbl_val.configure(text=f"{metrics.precision*100:.1f}%")
        self.card_rec.lbl_val.configure(text=f"{metrics.recall*100:.1f}%")
        self.card_f1.lbl_val.configure(text=f"{metrics.f1_score*100:.1f}%")

        # Feature importance table
        for item in self.tree.get_children():
            self.tree.delete(item)

        sorted_feats = sorted(metrics.feature_importance.items(), key=lambda x: x[1], reverse=True)
        for rank, (name, imp) in enumerate(sorted_feats, 1):
            self.tree.insert("", "end", values=(rank, name, f"{imp:.4f}"))

    def _reset_buttons(self):
        self.btn_train.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
