import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import joblib
import pandas as pd
import customtkinter as ctk
from data_processor import prepare_dataframe, prepare_unsupervised_dataframe
from models_classification import train_classification_model
from models_regression import train_regression_model
from unsupervised_learning import train_kmeans_model, train_isolation_forest
from nan_modal import NaNModal
from encoding_modal import EncodingModal


# =============================================================================
# MAIN CONTROLLER WINDOW (Manages stages and shared in-memory DataFrames)
# =============================================================================
class AutoMLApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("AutoML Studio Pro v2.0")
        self.minsize(1050, 680)
        self.selected_file_path = None
        self.original_df = None  # Immutable backup of the loaded dataset
        self.working_df = None   # Active in-memory DataFrame for preprocessing & training

        # Initialize all 3 stages once and store them in a dictionary
        self.frames = {
            "upload": UploadFrame(parent=self, controller=self),
            "preprocess": PreprocessFrame(parent=self, controller=self),
            "train": TrainingFrame(parent=self, controller=self),
            "train_unsupervised": UnsupervisedTrainingFrame(parent=self, controller=self),
        }
        self.learning_mode = None  # "supervised" or "unsupervised"
        self.current_frame = None
        self.show_frame("upload")

        # Maximize window once rendered
        self.after(0, self._maximize_window)

    def _maximize_window(self):
        """Cross-platform window maximization (Windows, macOS, Linux X11)."""
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)
            except tk.TclError:
                w = self.winfo_screenwidth()
                h = self.winfo_screenheight()
                self.geometry(f"{w}x{h}+0+0")

    def show_frame(self, frame_name):
        """Switches the visible stage without altering window dimensions."""
        if self.current_frame is not None:
            self.current_frame.pack_forget()

        self.current_frame = self.frames[frame_name]
        self.current_frame.pack(fill="both", expand=True)


# =============================================================================
# STAGE 1: DATASET UPLOAD SCREEN
# =============================================================================
class UploadFrame(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller

        # Keeps track of the selected mode ("supervised" / "unsupervised")
        self.mode_var = ctk.StringVar(value="")

        center_box = ctk.CTkFrame(self, fg_color="transparent")
        center_box.place(relx=0.5, rely=0.5, anchor="center")

        title = ctk.CTkLabel(
            center_box,
            text="AutoML Studio Pro",
            font=ctk.CTkFont(size=28, weight="bold"),
        )
        title.pack(pady=(0, 8))

        subtitle = ctk.CTkLabel(
            center_box,
            text="Select a learning mode, then load a CSV or Excel dataset.",
            font=ctk.CTkFont(size=14),
            text_color="#9CA3AF",
        )
        subtitle.pack(pady=(0, 24))

        # --- MODE SELECTION (SUPERVISED / UNSUPERVISED) ---
        mode_frame = ctk.CTkFrame(center_box, corner_radius=10, fg_color="#1F2937")
        mode_frame.pack(pady=(0, 24), ipadx=16, ipady=10)

        self.radio_supervised = ctk.CTkRadioButton(
            mode_frame,
            text="Supervised",
            variable=self.mode_var,
            value="supervised",
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.on_mode_selected,
        )
        self.radio_supervised.pack(side="left", padx=18, pady=8)

        self.radio_unsupervised = ctk.CTkRadioButton(
            mode_frame,
            text="Unsupervised",
            variable=self.mode_var,
            value="unsupervised",
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self.on_mode_selected,
        )
        self.radio_unsupervised.pack(side="left", padx=18, pady=8)

        # --- FILE SELECT BUTTON (Disabled until a mode is chosen) ---
        self.btn_select = ctk.CTkButton(
            center_box,
            text="📂 Select Data File (.csv / .xlsx)",
            width=300,
            height=58,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color="#374151",
            hover_color="#2ecc71",
            state="disabled",
            command=self.select_file,
        )
        self.btn_select.pack()

    def on_mode_selected(self):
        """Stores the chosen learning mode and enables the file selection button."""
        selected_mode = self.mode_var.get()
        if selected_mode in ("supervised", "unsupervised"):
            self.controller.learning_mode = selected_mode
            self.btn_select.configure(state="normal", fg_color="#27ae60")

    def select_file(self):
        if not self.controller.learning_mode:
            messagebox.showwarning(
                "Mode Required",
                "Please select Supervised or Unsupervised mode first.",
            )
            return

        file_path = filedialog.askopenfilename(
            title="Select Data File",
            filetypes=(("Data Files", "*.csv *.xlsx *.xls"), ("All Files", "*.*")),
        )
        if not file_path:
            return

        try:
            if file_path.lower().endswith(".csv"):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
        except Exception as e:
            messagebox.showerror("Read Error", f"Failed to read file:\n{e}")
            return

        self.controller.selected_file_path = file_path
        self.controller.original_df = df.copy()
        self.controller.working_df = df.copy()

        file_name = os.path.basename(file_path)
        self.controller.frames["preprocess"].load_data(
            file_name, self.controller.working_df
        )
        self.controller.show_frame("preprocess")


# =============================================================================
# STAGE 2: DATA PREPROCESSING & LIVE PREVIEW SCREEN
# =============================================================================
class PreprocessFrame(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller
        self.current_file_name = None

        # --- TOP BAR (Back Button + File Name + Reset Button) ---
        top_bar = ctk.CTkFrame(self, height=50, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=(14, 6))

        btn_back = ctk.CTkButton(
            top_bar,
            text="← Back",
            width=110,
            height=34,
            fg_color="#374151",
            hover_color="#4B5563",
            command=lambda: self.controller.show_frame("upload"),
        )
        btn_back.pack(side="left")

        self.lbl_file = ctk.CTkLabel(
            top_bar,
            text="Data Preprocessing | File: -",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.lbl_file.pack(side="left", padx=20)

        self.btn_reset = ctk.CTkButton(
            top_bar,
            text="↺ Reset Data",
            width=150,
            height=34,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#B45309",
            hover_color="#92400E",
            command=self.reset_data,
        )
        self.btn_reset.pack(side="right")

        # --- MAIN INVERTED-T GRID ---
        content_grid = ctk.CTkFrame(self, fg_color="transparent")
        content_grid.pack(fill="both", expand=True, padx=20, pady=(6, 18))

        content_grid.grid_rowconfigure(0, weight=1)
        content_grid.grid_rowconfigure(1, weight=0)
        content_grid.grid_columnconfigure(0, weight=1, minsize=310)
        content_grid.grid_columnconfigure(1, weight=3)

        # --- LEFT PANEL: PREPROCESSING TOOLS ---
        left_panel = ctk.CTkFrame(content_grid, corner_radius=12)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 12))

        ctk.CTkLabel(
            left_panel,
            text="Preprocessing Tools",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(18, 14))

        # Card 1: Missing Values (NaN)
        nan_card = ctk.CTkFrame(left_panel, corner_radius=10, fg_color="#1F2937")
        nan_card.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkLabel(
            nan_card,
            text="1. Missing Values (NaN)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 4))

        ctk.CTkLabel(
            nan_card,
            text="Drop rows or fill empty cells with mean, text, or numbers.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
            wraplength=260,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 10))

        ctk.CTkButton(
            nan_card,
            text="Open NaN Settings",
            height=36,
            command=self.open_nan_modal,
        ).pack(fill="x", padx=14, pady=(0, 14))

        # Card 2: Mapping & Encoding
        enc_card = ctk.CTkFrame(left_panel, corner_radius=10, fg_color="#1F2937")
        enc_card.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkLabel(
            enc_card,
            text="2. Mapping & Encoding",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 4))

        ctk.CTkLabel(
            enc_card,
            text="Convert categorical/text columns into numeric features.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
            wraplength=260,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 10))

        ctk.CTkButton(
            enc_card,
            text="Open Mapping & Encoding",
            height=36,
            command=self.open_encoding_modal,
        ).pack(fill="x", padx=14, pady=(0, 14))

        # --- RIGHT PANEL: LIVE DATA PREVIEW (FIRST 50 ROWS) ---
        right_panel = ctk.CTkFrame(content_grid, corner_radius=12)
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(10, 0), pady=(0, 12))

        ctk.CTkLabel(
            right_panel,
            text="Data Preview (First 50 Rows)",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(16, 10))

        table_container = ctk.CTkFrame(right_panel, fg_color="transparent")
        table_container.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        self._setup_dark_treeview(table_container)

        # --- BOTTOM BAR: TARGET SELECTION + DATA EXPORT + PROCEED TO TRAINING ---
        bottom_bar = ctk.CTkFrame(content_grid, corner_radius=12, height=80)
        bottom_bar.grid(row=1, column=0, columnspan=2, sticky="ew")

        # Target selection container (visible only in Supervised mode)
        self.target_box = ctk.CTkFrame(bottom_bar, fg_color="transparent")
        self.target_box.pack(side="left")

        self.lbl_target = ctk.CTkLabel(
            self.target_box,
            text="Target Column:",
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        self.lbl_target.pack(side="left", padx=(20, 12), pady=18)

        self.combo_target = ctk.CTkOptionMenu(
            self.target_box,
            width=300,
            height=40,
            font=ctk.CTkFont(size=14),
            values=["No file loaded"],
        )
        self.combo_target.pack(side="left", pady=18)

        self.export_box = ctk.CTkFrame(bottom_bar, fg_color="transparent")
        self.export_box.pack(side="left", padx=(18, 0), pady=10)

        self.btn_export_csv = ctk.CTkButton(
            self.export_box,
            text="📄 Export as CSV",
            width=165,
            height=26,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#0D9488",
            hover_color="#0F766E",
            command=lambda: self.export_data("csv"),
        )
        self.btn_export_csv.pack(pady=(0, 4))

        self.btn_export_excel = ctk.CTkButton(
            self.export_box,
            text="📊 Export as Excel",
            width=165,
            height=26,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            command=lambda: self.export_data("xlsx"),
        )
        self.btn_export_excel.pack()

        self.btn_go_train = ctk.CTkButton(
            bottom_bar,
            text="Proceed to Training →",
            width=230,
            height=42,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self.go_to_training,
        )
        self.btn_go_train.pack(side="right", padx=20, pady=18)

    def _setup_dark_treeview(self, parent):
        """Styles ttk.Treeview to match the dark CustomTkinter theme."""
        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "Dark.Treeview",
            background="#1E1E1E",
            foreground="#E5E7EB",
            rowheight=28,
            fieldbackground="#1E1E1E",
            borderwidth=0,
            font=("Arial", 11),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background="#2B2B2B",
            foreground="#FFFFFF",
            relief="flat",
            font=("Arial", 11, "bold"),
        )
        style.map("Dark.Treeview", background=[("selected", "#2563EB")])

        self.tree = ttk.Treeview(parent, show="headings", style="Dark.Treeview")

        y_scroll = ctk.CTkScrollbar(parent, orientation="vertical", command=self.tree.yview)
        x_scroll = ctk.CTkScrollbar(parent, orientation="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        y_scroll.pack(side="right", fill="y")
        x_scroll.pack(side="bottom", fill="x")
        self.tree.pack(fill="both", expand=True)

    def update_mode_ui(self):
        """Hides target column controls in Unsupervised mode and restores them in Supervised mode."""
        if self.controller.learning_mode == "unsupervised":
            self.target_box.pack_forget()
        else:
            if not self.target_box.winfo_ismapped():
                self.target_box.pack(side="left", before=self.export_box)

    def load_data(self, file_name, df):
        """Populates the preview table (first 50 rows) and updates target column options."""
        self.current_file_name = file_name
        self.lbl_file.configure(text=f"Data Preprocessing | File: {file_name}")

        self.tree.delete(*self.tree.get_children())

        columns = [str(col) for col in df.columns]
        self.tree["columns"] = columns
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=130, minwidth=90, anchor="center", stretch=False)

        preview_df = df.head(50).fillna("NaN")
        for row in preview_df.itertuples(index=False, name=None):
            self.tree.insert("", "end", values=row)

        if columns:
            self.combo_target.configure(values=columns)
            self.combo_target.set(columns[-1])

        self.update_mode_ui()

    def open_nan_modal(self):
        if self.controller.working_df is None:
            messagebox.showwarning("Warning", "Please load a dataset first.")
            return
        NaNModal(
            self.controller,
            self.controller.working_df.copy(),
            on_update=self.on_data_updated,
        )

    def open_encoding_modal(self):
        if self.controller.working_df is None:
            messagebox.showwarning("Warning", "Please load a dataset first.")
            return
        EncodingModal(
            self.controller,
            self.controller.working_df.copy(),
            on_update=self.on_data_updated,
        )

    def on_data_updated(self, new_df):
        """Syncs modified DataFrame from modals and refreshes the preview table."""
        self.controller.working_df = new_df
        self.load_data(self.current_file_name, new_df)

    def reset_data(self):
        """Reverts all preprocessing changes back to the original loaded DataFrame."""
        if self.controller.original_df is None:
            return

        if self.controller.working_df.equals(self.controller.original_df):
            messagebox.showinfo(
                "Info",
                "Dataset is already in its original state; no changes to reset.",
            )
            return

        confirm = messagebox.askyesno(
            "Reset Dataset",
            "All NaN cleaning and Encoding/Mapping changes will be reverted.\n"
            "Restore the dataset to its original state?",
        )
        if not confirm:
            return

        self.controller.working_df = self.controller.original_df.copy()
        self.load_data(self.current_file_name, self.controller.working_df)
        self.controller.frames["train"].clear_trained_model()
        self.controller.frames["train_unsupervised"].clear_trained_model()

    def go_to_training(self):
        if self.controller.learning_mode == "unsupervised":
            self.controller.frames["train_unsupervised"].on_enter_stage()
            self.controller.show_frame("train_unsupervised")
        else:
            selected_target = self.combo_target.get()
            self.controller.frames["train"].update_target_info(selected_target)
            self.controller.show_frame("train")

    def export_data(self, file_format):
        """Exports the current working_df as a CSV or Excel file."""
        if self.controller.working_df is None:
            messagebox.showwarning("Warning", "No dataset available to export.")
            return

        base_name = "processed_data"
        if getattr(self, "current_file_name", None):
            base_name = f"{os.path.splitext(self.current_file_name)[0]}_cleaned"

        if file_format == "csv":
            dialog_title = "Save Dataset as CSV"
            default_ext = ".csv"
            file_types = (("CSV File", "*.csv"), ("All Files", "*.*"))
        else:
            dialog_title = "Save Dataset as Excel"
            default_ext = ".xlsx"
            file_types = (("Excel File", "*.xlsx"), ("All Files", "*.*"))

        save_path = filedialog.asksaveasfilename(
            title=dialog_title,
            initialfile=f"{base_name}{default_ext}",
            defaultextension=default_ext,
            filetypes=file_types,
        )
        if not save_path:
            return

        if not save_path.lower().endswith(default_ext):
            save_path += default_ext

        try:
            if file_format == "csv":
                self.controller.working_df.to_csv(
                    save_path, index=False, encoding="utf-8-sig"
                )
            else:
                self.controller.working_df.to_excel(save_path, index=False)

            messagebox.showinfo(
                "Export Successful",
                f"Processed dataset saved successfully:\n{save_path}",
            )
        except Exception as e:
            messagebox.showerror(
                "Export Error",
                f"An error occurred while saving the file:\n{e}",
            )


# =============================================================================
# STAGE 3: MODEL TRAINING & EXPORT SCREEN
# =============================================================================
class TrainingFrame(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller

        self.target_column = None
        self.active_pipeline = None
        self.active_model_name = None
        self.active_features = None
        self.active_task_type = None

        # --- TOP BAR (Back Button + Active Target Info) ---
        top_bar = ctk.CTkFrame(self, height=50, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=(14, 10))

        btn_back = ctk.CTkButton(
            top_bar,
            text="← Back",
            width=110,
            height=34,
            fg_color="#374151",
            hover_color="#4B5563",
            command=lambda: self.controller.show_frame("preprocess"),
        )
        btn_back.pack(side="left")

        self.lbl_target_info = ctk.CTkLabel(
            top_bar,
            text="Model Training | Target Column: -",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.lbl_target_info.pack(side="left", padx=20)

        # --- MODEL SELECTION PANEL ---
        models_frame = ctk.CTkFrame(self, corner_radius=12)
        models_frame.pack(fill="both", expand=True, padx=24, pady=(6, 16))
        models_frame.grid_columnconfigure((0, 1, 2), weight=1)

        # Classification Models (Blue - 7 Models)
        ctk.CTkLabel(
            models_frame,
            text="Classification Models",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).grid(row=0, column=0, columnspan=3, pady=(18, 8))

        cls_models = [
            "Logistic Regression", "SVC", "Gaussian NB",
            "KNN Classifier", "Random Forest Classifier", "XGBoost Classifier",
            "LightGBM Classifier",
        ]
        for idx, name in enumerate(cls_models):
            row = 1 + (idx // 3)
            col = idx % 3
            colspan = 3 if idx == 6 else 1
            btn = ctk.CTkButton(
                models_frame,
                text=name,
                height=44,
                font=ctk.CTkFont(size=14, weight="bold"),
                command=lambda m=name: self.run_model(
                    train_classification_model, m, "Classification"
                ),
            )
            btn.grid(row=row, column=col, columnspan=colspan, padx=12, pady=8, sticky="ew")

        # Regression Models (Orange - 6 Models)
        ctk.CTkLabel(
            models_frame,
            text="Regression Models",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).grid(row=4, column=0, columnspan=3, pady=(24, 8))

        reg_models = [
            "Linear Regression", "SVR", "KNN Regression",
            "Random Forest Regression", "XGBoost Regression", "LightGBM Regression",
        ]
        for idx, name in enumerate(reg_models):
            row = 5 + (idx // 3)
            col = idx % 3
            btn = ctk.CTkButton(
                models_frame,
                text=name,
                height=44,
                font=ctk.CTkFont(size=14, weight="bold"),
                fg_color="#d35400",
                hover_color="#e67e22",
                command=lambda m=name: self.run_model(
                    train_regression_model, m, "Regression"
                ),
            )
            btn.grid(row=row, column=col, padx=12, pady=8, sticky="ew")

        # --- BOTTOM BAR: EXPORT TRAINED MODEL (.pkl) ---
        export_bar = ctk.CTkFrame(self, fg_color="transparent")
        export_bar.pack(fill="x", padx=24, pady=(0, 20))

        self.btn_export = ctk.CTkButton(
            export_bar,
            text="💾 Export Trained Model (.pkl)",
            height=46,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            state="disabled",
            command=self.export_model,
        )
        self.btn_export.pack(fill="x")

    def clear_trained_model(self):
        """Clears cached model state and locks the export button."""
        self.active_pipeline = None
        self.active_model_name = None
        self.active_features = None
        self.active_task_type = None
        self.btn_export.configure(state="disabled")

    def update_target_info(self, target_name):
        """Stores the selected target column and resets any previous model state."""
        self.target_column = target_name
        self.lbl_target_info.configure(text=f"Model Training | Target Column: {target_name}")
        self.clear_trained_model()

    def run_model(self, train_func, model_name, task_type):
        working_df = self.controller.working_df
        if working_df is None or not self.target_column:
            messagebox.showerror(
                "Missing Information",
                "Please load a dataset and select a target column first.",
            )
            return

        success, result = prepare_dataframe(working_df, self.target_column)
        if not success:
            messagebox.showerror("Data Validation Error", result)
            return

        X, y = result

        try:
            metrics, pipeline = train_func(X, y, model_name)
            self.active_pipeline = pipeline
            self.active_model_name = model_name
            self.active_features = X.columns.tolist()
            self.active_task_type = task_type
            self.btn_export.configure(state="normal")

            if task_type.lower() == "classification":
                f1, auc, cm = metrics["F1"], metrics["AUC"], metrics["CM"]
                score = f1
                message = f"F1 Score: {f1:.4f}\nAUC: {auc}\n\nConfusion Matrix:\n{cm}"
            else:
                r2, mae, mse = metrics["R2"], metrics["MAE"], metrics["MSE"]
                score = r2
                message = f"R2 Score: {r2:.4f}\nMAE: {mae:.4f}\nMSE: {mse:.4f}"

            if score >= 0.80:
                messagebox.showinfo(
                    "Model Success!",
                    f"Great! {model_name} trained successfully.\n\n{message}",
                )
            else:
                messagebox.showwarning(
                    "Low Score",
                    f"{model_name} trained, but the score is below 0.80.\n\n{message}",
                )

        except Exception as e:
            messagebox.showerror("Engine Error", f"Training failed:\n{str(e)}")

    def export_model(self):
        """Serializes the trained pipeline along with feature metadata into a .pkl bundle."""
        if self.active_pipeline is None:
            messagebox.showwarning("Warning", "No trained model available to export.")
            return

        safe_name = self.active_model_name.lower().replace(" ", "_")
        default_filename = f"{safe_name}_model.pkl"

        save_path = filedialog.asksaveasfilename(
            title="Save Trained Model (.pkl)",
            initialfile=default_filename,
            defaultextension=".pkl",
            filetypes=(("Pickle / Joblib Model", "*.pkl"), ("All Files", "*.*")),
        )
        if not save_path:
            return

        if not save_path.lower().endswith(".pkl"):
            save_path += ".pkl"

        model_bundle = {
            "model": self.active_pipeline,
            "model_name": self.active_model_name,
            "task_type": self.active_task_type,
            "target_column": self.target_column,
            "features": self.active_features,
        }

        try:
            joblib.dump(model_bundle, save_path)
            messagebox.showinfo(
                "Model Exported",
                f"'{self.active_model_name}' was bundled and saved successfully:\n{save_path}\n\n"
                f"Bundle Contents: Trained Pipeline + {len(self.active_features)} Feature Columns",
            )
        except Exception as e:
            messagebox.showerror(
                "Export Error",
                f"An error occurred while saving the model:\n{e}",
            )

# =============================================================================
# STAGE 4: UNSUPERVISED MODEL TRAINING & EXPORT SCREEN
# =============================================================================
class UnsupervisedTrainingFrame(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller

        self.active_pipeline = None
        self.active_model_name = None
        self.active_features = None
        self.active_task_type = None
        self.active_params = None

        # --- TOP BAR (Back Button + Title) ---
        top_bar = ctk.CTkFrame(self, height=50, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=(14, 10))

        btn_back = ctk.CTkButton(
            top_bar,
            text="← Back",
            width=110,
            height=34,
            fg_color="#374151",
            hover_color="#4B5563",
            command=lambda: self.controller.show_frame("preprocess"),
        )
        btn_back.pack(side="left")

        self.lbl_title = ctk.CTkLabel(
            top_bar,
            text="Unsupervised Model Training | Clustering & Anomaly Detection",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.lbl_title.pack(side="left", padx=20)

        # --- CENTER PANEL: TWO SIDE-BY-SIDE CENTERED MODEL CARDS ---
        center_panel = ctk.CTkFrame(self, corner_radius=12)
        center_panel.pack(fill="both", expand=True, padx=24, pady=(6, 16))

        cards_wrapper = ctk.CTkFrame(center_panel, fg_color="transparent")
        cards_wrapper.place(relx=0.5, rely=0.5, anchor="center")

        # --- CARD 1: K-MEANS CLUSTERING ---
        kmeans_card = ctk.CTkFrame(cards_wrapper, corner_radius=14, fg_color="#1F2937", width=360)
        kmeans_card.grid(row=0, column=0, padx=18, pady=12, sticky="nsew")

        ctk.CTkLabel(
            kmeans_card,
            text="K-Means Clustering",
            font=ctk.CTkFont(size=19, weight="bold"),
            text_color="#60A5FA",
        ).pack(pady=(24, 6), padx=24)

        ctk.CTkLabel(
            kmeans_card,
            text="Group similar data points into k distinct clusters\nbased on distance (StandardScaler included).",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
            justify="center",
        ).pack(pady=(0, 18), padx=24)

        k_input_row = ctk.CTkFrame(kmeans_card, fg_color="transparent")
        k_input_row.pack(pady=(0, 18))

        ctk.CTkLabel(
            k_input_row,
            text="Clusters (k):",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left", padx=(0, 10))

        self.entry_k = ctk.CTkEntry(
            k_input_row,
            width=90,
            height=34,
            justify="center",
            font=ctk.CTkFont(size=13),
        )
        self.entry_k.insert(0, "3")
        self.entry_k.pack(side="left")

        self.btn_kmeans = ctk.CTkButton(
            kmeans_card,
            text="Train K-Means Model",
            width=260,
            height=48,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self.run_kmeans,
        )
        self.btn_kmeans.pack(pady=(0, 26), padx=24)

        # --- CARD 2: ISOLATION FOREST (ANOMALY DETECTION) ---
        iso_card = ctk.CTkFrame(cards_wrapper, corner_radius=14, fg_color="#1F2937", width=360)
        iso_card.grid(row=0, column=1, padx=18, pady=12, sticky="nsew")

        ctk.CTkLabel(
            iso_card,
            text="Isolation Forest",
            font=ctk.CTkFont(size=19, weight="bold"),
            text_color="#C084FC",
        ).pack(pady=(24, 6), padx=24)

        ctk.CTkLabel(
            iso_card,
            text="Detect outliers and anomalous rows in your dataset\n(1 = Normal, -1 = Anomaly).",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
            justify="center",
        ).pack(pady=(0, 18), padx=24)

        cont_input_row = ctk.CTkFrame(iso_card, fg_color="transparent")
        cont_input_row.pack(pady=(0, 18))

        ctk.CTkLabel(
            cont_input_row,
            text="Contamination:",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(side="left", padx=(0, 10))

        self.entry_contamination = ctk.CTkEntry(
            cont_input_row,
            width=90,
            height=34,
            justify="center",
            font=ctk.CTkFont(size=13),
        )
        self.entry_contamination.insert(0, "0.05")
        self.entry_contamination.pack(side="left")

        self.btn_isolation = ctk.CTkButton(
            iso_card,
            text="Train Anomaly Detection",
            width=260,
            height=48,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#7C3AED",
            hover_color="#6D28D9",
            command=self.run_isolation_forest,
        )
        self.btn_isolation.pack(pady=(0, 26), padx=24)

        # --- BOTTOM BAR: EXPORT TRAINED MODEL (.pkl) ---
        export_bar = ctk.CTkFrame(self, fg_color="transparent")
        export_bar.pack(fill="x", padx=24, pady=(0, 20))

        self.btn_export = ctk.CTkButton(
            export_bar,
            text="💾 Export Trained Model (.pkl)",
            height=46,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            state="disabled",
            command=self.export_model,
        )
        self.btn_export.pack(fill="x")

    def on_enter_stage(self):
        """Resets any previously cached unsupervised model when entering Stage 4."""
        self.clear_trained_model()

    def clear_trained_model(self):
        """Clears cached model state and locks the export button."""
        self.active_pipeline = None
        self.active_model_name = None
        self.active_features = None
        self.active_task_type = None
        self.active_params = None
        self.btn_export.configure(state="disabled")

    def run_kmeans(self):
        working_df = self.controller.working_df
        if working_df is None:
            messagebox.showerror("Missing Data", "Please load a dataset first.")
            return

        # Parse n_clusters (k)
        raw_k = self.entry_k.get().strip()
        try:
            n_clusters = int(raw_k)
        except ValueError:
            messagebox.showwarning("Invalid Input", "Clusters (k) must be a valid integer (e.g., 3).")
            return

        success, result = prepare_unsupervised_dataframe(working_df)
        if not success:
            messagebox.showerror("Data Validation Error", result)
            return

        X = result

        try:
            metrics, pipeline, _labels = train_kmeans_model(X, n_clusters=n_clusters)
            self.active_pipeline = pipeline
            self.active_model_name = "KMeans Clustering"
            self.active_features = X.columns.tolist()
            self.active_task_type = "Unsupervised - Clustering"
            self.active_params = {"n_clusters": n_clusters}
            self.btn_export.configure(state="normal")

            dist_lines = "\n".join(
                f"  • {cluster_name}: {count} rows"
                for cluster_name, count in metrics["Cluster_Counts"].items()
            )
            message = (
                f"Clusters (k): {metrics['n_clusters']}\n"
                f"Silhouette Score: {metrics['Silhouette']:.4f}\n"
                f"Inertia (WCSS): {metrics['Inertia']:.2f}\n\n"
                f"Cluster Distribution:\n{dist_lines}"
            )
            messagebox.showinfo("K-Means Training Complete", message)

        except Exception as e:
            messagebox.showerror("Engine Error", f"K-Means training failed:\n{str(e)}")

    def run_isolation_forest(self):
        working_df = self.controller.working_df
        if working_df is None:
            messagebox.showerror("Missing Data", "Please load a dataset first.")
            return

        # Parse contamination ('auto' or float in (0, 0.5])
        raw_cont = self.entry_contamination.get().strip()
        if raw_cont.lower() == "auto":
            contamination = "auto"
        else:
            try:
                contamination = float(raw_cont.replace(",", "."))
            except ValueError:
                messagebox.showwarning(
                    "Invalid Input",
                    "Contamination must be a number between 0 and 0.5 (e.g., 0.05), or 'auto'.",
                )
                return

        success, result = prepare_unsupervised_dataframe(working_df)
        if not success:
            messagebox.showerror("Data Validation Error", result)
            return

        X = result

        try:
            metrics, pipeline, _labels = train_isolation_forest(X, contamination=contamination)
            self.active_pipeline = pipeline
            self.active_model_name = "Isolation Forest"
            self.active_features = X.columns.tolist()
            self.active_task_type = "Unsupervised - Anomaly Detection"
            self.active_params = {"contamination": contamination}
            self.btn_export.configure(state="normal")

            message = (
                f"Total Rows: {metrics['Total_Rows']}\n"
                f"Normal Rows (1): {metrics['Normal_Count']}\n"
                f"Detected Anomalies (-1): {metrics['Anomaly_Count']} ({metrics['Anomaly_Ratio']}%)\n\n"
                f"Mean Anomaly Score: {metrics['Mean_Score']:.4f}\n"
                f"Min Anomaly Score: {metrics['Min_Score']:.4f}"
            )
            messagebox.showinfo("Isolation Forest Complete", message)

        except Exception as e:
            messagebox.showerror("Engine Error", f"Isolation Forest training failed:\n{str(e)}")

    def export_model(self):
        """Serializes the trained unsupervised pipeline and metadata into a .pkl bundle."""
        if self.active_pipeline is None:
            messagebox.showwarning("Warning", "No trained model available to export.")
            return

        safe_name = self.active_model_name.lower().replace(" ", "_")
        default_filename = f"{safe_name}_model.pkl"

        save_path = filedialog.asksaveasfilename(
            title="Save Trained Model (.pkl)",
            initialfile=default_filename,
            defaultextension=".pkl",
            filetypes=(("Pickle / Joblib Model", "*.pkl"), ("All Files", "*.*")),
        )
        if not save_path:
            return

        if not save_path.lower().endswith(".pkl"):
            save_path += ".pkl"

        model_bundle = {
            "model": self.active_pipeline,
            "model_name": self.active_model_name,
            "task_type": self.active_task_type,
            "params": self.active_params,
            "features": self.active_features,
        }

        try:
            joblib.dump(model_bundle, save_path)
            messagebox.showinfo(
                "Model Exported",
                f"'{self.active_model_name}' was bundled and saved successfully:\n{save_path}\n\n"
                f"Bundle Contents: Trained Pipeline + {len(self.active_features)} Feature Columns",
            )
        except Exception as e:
            messagebox.showerror(
                "Export Error",
                f"An error occurred while saving the model:\n{e}",
            )

if __name__ == "__main__":
    app = AutoMLApp()
    app.mainloop()