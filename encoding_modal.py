import math
from tkinter import messagebox
import customtkinter as ctk
import pandas as pd
from sklearn.preprocessing import LabelEncoder


class MappingModal(ctk.CTkToplevel):
    """Sub-modal allowing users to assign custom numeric values to each category."""

    def __init__(self, parent, col_name, unique_values, on_apply):
        super().__init__(parent)
        self.parent = parent
        self.col_name = col_name
        self.unique_values = unique_values
        self.on_apply = on_apply
        self.entry_widgets = {}  # {original_value: CTkEntry}

        self.title(f"Manual Mapping — {col_name}")
        self.minsize(520, 440)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._close_modal)

        self._build_ui()
        self.after(50, self._resize_and_focus)

    def _resize_and_focus(self):
        """Centers the sub-modal over the parent EncodingModal and grabs focus."""
        parent_w = self.parent.winfo_width()
        parent_h = self.parent.winfo_height()
        parent_x = self.parent.winfo_rootx()
        parent_y = self.parent.winfo_rooty()

        modal_w = max(int(parent_w * 0.62), 520)
        modal_h = max(int(parent_h * 0.72), 440)

        pos_x = parent_x + (parent_w - modal_w) // 2
        pos_y = parent_y + (parent_h - modal_h) // 2

        self.geometry(f"{modal_w}x{modal_h}+{pos_x}+{pos_y}")
        self.lift()
        self.focus_force()
        try:
            self.grab_set()
        except Exception:
            pass

    def _close_modal(self):
        """Closes the sub-modal and restores focus/grab back to EncodingModal."""
        self.destroy()
        if self.parent.winfo_exists():
            self.parent.lift()
            self.parent.focus_force()
            try:
                self.parent.grab_set()
            except Exception:
                pass

    def _build_ui(self):
        # --- HEADER ---
        header = ctk.CTkLabel(
            self,
            text=f"Manual Mapping: '{self.col_name}'",
            font=ctk.CTkFont(size=19, weight="bold"),
        )
        header.pack(anchor="w", padx=22, pady=(18, 4))

        sub = ctk.CTkLabel(
            self,
            text="Assign a numeric value to each category (e.g., Low -> 0, Medium -> 1, High -> 2).",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        )
        sub.pack(anchor="w", padx=22, pady=(0, 12))

        # --- TABLE HEADERS ---
        col_headers = ctk.CTkFrame(self, corner_radius=8, fg_color="#1F2937")
        col_headers.pack(fill="x", padx=22, pady=(0, 6))
        col_headers.grid_columnconfigure(0, weight=1)
        col_headers.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            col_headers,
            text="Column Values",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#60A5FA",
        ).grid(row=0, column=0, sticky="w", padx=16, pady=10)

        ctk.CTkLabel(
            col_headers,
            text="Mapped Numeric Value",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#34D399",
        ).grid(row=0, column=1, sticky="e", padx=16, pady=10)

        # --- BOTTOM ACTION BAR ---
        bottom_bar = ctk.CTkFrame(self, fg_color="transparent")
        bottom_bar.pack(side="bottom", fill="x", padx=22, pady=(10, 18))

        btn_cancel = ctk.CTkButton(
            bottom_bar,
            text="Cancel",
            width=100,
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#374151",
            hover_color="#4B5563",
            command=self._close_modal,
        )
        btn_cancel.pack(side="left")

        btn_apply = ctk.CTkButton(
            bottom_bar,
            text="✓ Apply Mapping",
            width=180,
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            command=self._submit_mapping,
        )
        btn_apply.pack(side="right")

        # --- VALUE -> NUMBER INPUT ROWS ---
        rows_container = ctk.CTkScrollableFrame(self, corner_radius=10)
        rows_container.pack(fill="both", expand=True, padx=22, pady=(0, 4))

        for val in self.unique_values:
            row_box = ctk.CTkFrame(rows_container, corner_radius=8, fg_color="#262626")
            row_box.pack(fill="x", padx=4, pady=4)
            row_box.grid_columnconfigure(0, weight=1)
            row_box.grid_columnconfigure(1, weight=1)

            lbl_val = ctk.CTkLabel(
                row_box,
                text=str(val),
                font=ctk.CTkFont(size=14, weight="bold"),
                anchor="w",
            )
            lbl_val.grid(row=0, column=0, sticky="w", padx=14, pady=10)

            entry = ctk.CTkEntry(
                row_box,
                width=180,
                height=34,
                placeholder_text="Enter a number",
                font=ctk.CTkFont(size=13),
            )
            entry.grid(row=0, column=1, sticky="e", padx=14, pady=8)
            entry.bind("<Return>", lambda _e: self._submit_mapping())

            self.entry_widgets[val] = entry

    def _submit_mapping(self):
        """Validates all inputs as numbers and sends the mapping dict to EncodingModal."""
        mapping_dict = {}

        for orig_val, entry in self.entry_widgets.items():
            raw_text = entry.get().strip()
            if not raw_text:
                messagebox.showwarning(
                    "Missing Value",
                    f"No number entered for '{orig_val}'.\n"
                    "All fields must be filled to prevent NaN values.",
                    parent=self,
                )
                entry.focus_set()
                return

            try:
                if "." in raw_text or "," in raw_text:
                    parsed_num = float(raw_text.replace(",", "."))
                    if math.isnan(parsed_num) or math.isinf(parsed_num):
                        raise ValueError
                else:
                    parsed_num = int(raw_text)
            except ValueError:
                messagebox.showwarning(
                    "Invalid Number",
                    f"'{raw_text}' entered for '{orig_val}' is not a valid number.",
                    parent=self,
                )
                entry.focus_set()
                return

            mapping_dict[orig_val] = parsed_num

        self._close_modal()
        self.on_apply(mapping_dict)


class EncodingModal(ctk.CTkToplevel):
    """Modal window for dropping or encoding categorical/text columns."""

    MAX_ONEHOT_CATEGORIES = 20   # Prevents dimensionality explosion in One-Hot
    MAX_MAPPING_CATEGORIES = 40  # Prevents UI overflow in Manual Mapping

    def __init__(self, parent, df, on_update=None):
        super().__init__(parent)
        self.parent = parent
        self.df = df
        self.on_update = on_update

        self.selected_col = None
        self.row_widgets = {}
        self.var_drop_first = ctk.BooleanVar(value=False)

        self.title("Mapping & Encoding Settings")
        self.minsize(960, 560)

        self.transient(parent)
        self._build_ui()

        self.after(50, self._resize_and_focus)

    def _resize_and_focus(self):
        """Sizes the modal to 65% of the parent window, centers it, and grabs focus."""
        parent_w = self.parent.winfo_width()
        parent_h = self.parent.winfo_height()
        parent_x = self.parent.winfo_rootx()
        parent_y = self.parent.winfo_rooty()

        modal_w = max(int(parent_w * 0.65), 960)
        modal_h = max(int(parent_h * 0.62), 560)

        pos_x = parent_x + (parent_w - modal_w) // 2
        pos_y = parent_y + (parent_h - modal_h) // 2

        self.geometry(f"{modal_w}x{modal_h}+{pos_x}+{pos_y}")
        self.lift()
        self.focus_force()
        try:
            self.grab_set()
        except Exception:
            pass

    def _build_ui(self):
        # --- TOP BAR (Left: Title | Right: Preview & Smart Recommendation Card) ---
        top_bar = ctk.CTkFrame(self, fg_color="transparent")
        top_bar.pack(fill="x", padx=24, pady=(20, 12))
        top_bar.grid_columnconfigure(0, weight=1)
        top_bar.grid_columnconfigure(1, weight=1)

        header = ctk.CTkLabel(
            top_bar,
            text="Mapping & Encoding Settings",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        header.grid(row=0, column=0, sticky="nw", pady=(4, 0))

        preview_card = ctk.CTkFrame(top_bar, corner_radius=10, fg_color="#1F2937")
        preview_card.grid(row=0, column=1, sticky="ew")

        self.lbl_preview_title = ctk.CTkLabel(
            preview_card,
            text="Selected Column: -",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#9CA3AF",
            anchor="w",
        )
        self.lbl_preview_title.pack(anchor="w", padx=14, pady=(10, 2))

        self.lbl_preview_values = ctk.CTkLabel(
            preview_card,
            text="Click a column below to inspect its unique values.",
            font=ctk.CTkFont(size=12),
            text_color="#E5E7EB",
            anchor="w",
            justify="left",
            wraplength=420,
        )
        self.lbl_preview_values.pack(anchor="w", padx=14, pady=(0, 4))

        self.lbl_recommendation = ctk.CTkLabel(
            preview_card,
            text="",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#38BDF8",
            anchor="w",
            justify="left",
            wraplength=420,
        )
        self.lbl_recommendation.pack(anchor="w", padx=14, pady=(0, 10))

        # --- BOTTOM ACTION BAR ---
        bottom_bar = ctk.CTkFrame(self, fg_color="transparent")
        bottom_bar.pack(side="bottom", fill="x", padx=24, pady=(10, 20))

        self.btn_drop_col = ctk.CTkButton(
            bottom_bar,
            text="🗑️ Drop Column",
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#374151",
            hover_color="#B91C1C",
            state="disabled",
            command=self._drop_selected_column,
        )
        self.btn_drop_col.pack(side="left", padx=(0, 10))

        self.btn_label_encode = ctk.CTkButton(
            bottom_bar,
            text="Label Encoding (0/1)",
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#374151",
            hover_color="#1D4ED8",
            state="disabled",
            command=self._apply_label_encoding,
        )
        self.btn_label_encode.pack(side="left", padx=(0, 10))

        self.btn_onehot_encode = ctk.CTkButton(
            bottom_bar,
            text="One-Hot Encoding",
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#374151",
            hover_color="#6D28D9",
            state="disabled",
            command=self._apply_onehot_encoding,
        )
        self.btn_onehot_encode.pack(side="left", padx=(0, 8))

        self.chk_drop_first = ctk.CTkCheckBox(
            bottom_bar,
            text="drop_first",
            variable=self.var_drop_first,
            checkbox_width=18,
            checkbox_height=18,
            font=ctk.CTkFont(size=12, weight="bold"),
            state="disabled",
        )
        self.chk_drop_first.pack(side="left", padx=(0, 14))

        self.btn_manual_map = ctk.CTkButton(
            bottom_bar,
            text="Manual Mapping",
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#374151",
            hover_color="#047857",
            state="disabled",
            command=self._open_mapping_modal,
        )
        self.btn_manual_map.pack(side="left")

        # --- CENTER: CATEGORICAL COLUMNS LIST ---
        ctk.CTkLabel(
            self,
            text="Categorical / Text Columns (Click a column to transform)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(4, 8))

        self.list_frame = ctk.CTkScrollableFrame(self, corner_radius=12)
        self.list_frame.pack(fill="both", expand=True, padx=24, pady=(0, 6))

        self._populate_column_list()

    def _get_categorical_columns(self):
        """Returns object, string, and category columns from the current DataFrame."""
        return self.df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

    def _populate_column_list(self):
        """Populates the list of categorical columns with unique value counts."""
        for widget in self.list_frame.winfo_children():
            widget.destroy()
        self.row_widgets.clear()

        cat_cols = self._get_categorical_columns()

        if not cat_cols:
            lbl_empty = ctk.CTkLabel(
                self.list_frame,
                text="All columns are already numeric — no encoding required.",
                font=ctk.CTkFont(size=15, weight="bold"),
                text_color="#10B981",
            )
            lbl_empty.pack(pady=60)
            return

        for col_name in cat_cols:
            unique_count = int(self.df[col_name].nunique(dropna=True))
            is_selected = col_name == self.selected_col

            row_box = ctk.CTkFrame(
                self.list_frame,
                corner_radius=8,
                fg_color="#1E3A8A" if is_selected else "#262626",
                border_width=2 if is_selected else 0,
                border_color="#3B82F6",
                cursor="hand2",
            )
            row_box.pack(fill="x", padx=6, pady=4)

            lbl_name = ctk.CTkLabel(
                row_box,
                text=str(col_name),
                font=ctk.CTkFont(size=14, weight="bold"),
                anchor="w",
                cursor="hand2",
            )
            lbl_name.pack(side="left", padx=14, pady=10)

            if unique_count == 2:
                badge_color = "#38BDF8"
            elif unique_count <= self.MAX_MAPPING_CATEGORIES:
                badge_color = "#F59E0B"
            else:
                badge_color = "#EF4444"

            lbl_badge = ctk.CTkLabel(
                row_box,
                text=f"{unique_count} unique values",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color=badge_color,
                anchor="e",
                cursor="hand2",
            )
            lbl_badge.pack(side="right", padx=14, pady=10)

            for w in (row_box, lbl_name, lbl_badge):
                w.bind("<Button-1>", lambda _e, c=col_name: self._select_column(c))

            self.row_widgets[col_name] = row_box

    def _select_column(self, col_name):
        """Highlights the selected column and updates preview and button states."""
        if self.selected_col in self.row_widgets:
            self.row_widgets[self.selected_col].configure(
                fg_color="#262626", border_width=0
            )

        self.selected_col = col_name

        if col_name in self.row_widgets:
            self.row_widgets[col_name].configure(
                fg_color="#1E3A8A", border_width=2, border_color="#3B82F6"
            )

        self._update_preview_panel()
        self._update_action_buttons()

    def _update_action_buttons(self):
        """Enables or locks action buttons based on unique value cardinality."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            self.btn_drop_col.configure(state="disabled", fg_color="#374151")
            self.btn_label_encode.configure(state="disabled", fg_color="#374151")
            self.btn_onehot_encode.configure(state="disabled", fg_color="#374151")
            self.chk_drop_first.configure(state="disabled")
            self.btn_manual_map.configure(state="disabled", fg_color="#374151")
            return

        self.btn_drop_col.configure(state="normal", fg_color="#DC2626")

        unique_count = int(self.df[self.selected_col].nunique(dropna=True))

        # Label Encoding: strictly binary (2 unique values)
        if unique_count == 2:
            self.btn_label_encode.configure(state="normal", fg_color="#2563EB")
        else:
            self.btn_label_encode.configure(state="disabled", fg_color="#374151")

        # One-Hot Encoding: 3 to 20 unique values
        if 3 <= unique_count <= self.MAX_ONEHOT_CATEGORIES:
            self.btn_onehot_encode.configure(state="normal", fg_color="#7C3AED")
            self.chk_drop_first.configure(state="normal")
        else:
            self.btn_onehot_encode.configure(state="disabled", fg_color="#374151")
            self.chk_drop_first.configure(state="disabled")

        # Manual Mapping: 2 to 40 unique values
        if 2 <= unique_count <= self.MAX_MAPPING_CATEGORIES:
            self.btn_manual_map.configure(state="normal", fg_color="#059669")
        else:
            self.btn_manual_map.configure(state="disabled", fg_color="#374151")

    def _update_preview_panel(self):
        """Displays unique values and context-aware encoding advice in the top card."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            self.lbl_preview_title.configure(text="Selected Column: -", text_color="#9CA3AF")
            self.lbl_preview_values.configure(
                text="Click a column below to inspect its unique values."
            )
            self.lbl_recommendation.configure(text="")
            return

        unique_vals = self.df[self.selected_col].dropna().unique().tolist()
        unique_count = len(unique_vals)

        if unique_count <= 8:
            vals_text = f"Values: {unique_vals}"
        else:
            vals_text = f"Values: {unique_vals[:8]} ... (+{unique_count - 8} more)"

        self.lbl_preview_title.configure(
            text=f"Selected Column: {self.selected_col} ({unique_count} unique)",
            text_color="#60A5FA",
        )
        self.lbl_preview_values.configure(text=vals_text)

        if unique_count == 2:
            self.lbl_recommendation.configure(
                text="Tip: Binary column — use Label Encoding (0/1) or Manual Mapping.",
                text_color="#38BDF8",
            )
        elif 3 <= unique_count <= self.MAX_ONEHOT_CATEGORIES:
            self.lbl_recommendation.configure(
                text="Tip: 3–20 values — use One-Hot Encoding for nominal data, or Manual Mapping for ordinal data.",
                text_color="#FBBF24",
            )
        elif self.MAX_ONEHOT_CATEGORIES < unique_count <= self.MAX_MAPPING_CATEGORIES:
            self.lbl_recommendation.configure(
                text=(
                    f"Info: Exceeds {self.MAX_ONEHOT_CATEGORIES} categories (One-Hot disabled) — "
                    f"use Manual Mapping (max {self.MAX_MAPPING_CATEGORIES}) or Drop Column."
                ),
                text_color="#FB923C",
            )
        elif unique_count > self.MAX_MAPPING_CATEGORIES:
            self.lbl_recommendation.configure(
                text=f"Warning: Exceeds {self.MAX_MAPPING_CATEGORIES} unique values — consider dropping if it is an ID/Name column.",
                text_color="#EF4444",
            )
        else:
            self.lbl_recommendation.configure(
                text="Tip: Constant column (1 unique value) — safe to drop.",
                text_color="#9CA3AF",
            )

    def _commit_update(self):
        """Resets selection, syncs the main DataFrame, and refreshes the column list."""
        self.selected_col = None
        self._update_action_buttons()
        self._update_preview_panel()

        if self.on_update:
            self.on_update(self.df)

        self._populate_column_list()

    def _drop_selected_column(self):
        """Removes the selected column from the DataFrame."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        if len(self.df.columns) <= 1:
            messagebox.showwarning(
                "Warning",
                "Cannot drop the last remaining column in the dataset.",
                parent=self,
            )
            return

        self.df = self.df.drop(columns=[self.selected_col]).copy()
        self._commit_update()

    def _apply_label_encoding(self):
        """Encodes a binary (2-value) column into 0/1 integers via LabelEncoder."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count > 0:
            messagebox.showwarning(
                "Missing Values (NaN)",
                f"Column '{self.selected_col}' contains {nan_count} NaN values.\n"
                "Please clean missing values in NaN Settings before applying Label Encoding.",
                parent=self,
            )
            return

        unique_count = int(self.df[self.selected_col].nunique(dropna=True))
        if unique_count != 2:
            messagebox.showwarning(
                "Invalid Column",
                "Label Encoding is restricted to strictly binary (2 unique values) columns.",
                parent=self,
            )
            return

        le = LabelEncoder()
        self.df = self.df.copy()
        self.df[self.selected_col] = le.fit_transform(
            self.df[self.selected_col].astype(str)
        )

        self._commit_update()

    def _apply_onehot_encoding(self):
        """Applies pd.get_dummies (0/1) to a nominal column (3–20 unique values)."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        if (
            getattr(self.parent, "learning_mode", "supervised") == "supervised"
            and hasattr(self.parent, "frames")
            and "preprocess" in self.parent.frames
        ):
            active_target = self.parent.frames["preprocess"].combo_target.get()
            if self.selected_col == active_target:
                messagebox.showwarning(
                    "Target Column Protected",
                    f"'{self.selected_col}' is currently selected as the Target Column.\n"
                    "One-Hot Encoding cannot be applied to the target; select a different target first.",
                    parent=self,
                )
                return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count > 0:
            messagebox.showwarning(
                "Missing Values (NaN)",
                f"Column '{self.selected_col}' contains {nan_count} NaN values.\n"
                "Please clean missing values in NaN Settings before applying One-Hot Encoding.",
                parent=self,
            )
            return

        unique_count = int(self.df[self.selected_col].nunique(dropna=True))
        if unique_count < 3:
            messagebox.showwarning(
                "Invalid Column",
                "One-Hot Encoding requires at least 3 unique values.\n"
                "Use Label Encoding (0/1) for binary columns.",
                parent=self,
            )
            return

        if unique_count > self.MAX_ONEHOT_CATEGORIES:
            messagebox.showwarning(
                "Too Many Categories",
                f"Column '{self.selected_col}' has {unique_count} unique values.\n"
                f"One-Hot Encoding is capped at {self.MAX_ONEHOT_CATEGORIES} categories.",
                parent=self,
            )
            return

        drop_first = bool(self.var_drop_first.get())
        self.df = pd.get_dummies(
            self.df,
            columns=[self.selected_col],
            drop_first=drop_first,
            dtype=int,
        )

        self._commit_update()

    def _open_mapping_modal(self):
        """Opens the Manual Mapping sub-modal for the selected column."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count > 0:
            messagebox.showwarning(
                "Missing Values (NaN)",
                f"Column '{self.selected_col}' contains {nan_count} NaN values.\n"
                "Please clean missing values in NaN Settings before applying Manual Mapping.",
                parent=self,
            )
            return

        unique_vals = self.df[self.selected_col].dropna().unique().tolist()
        if not (2 <= len(unique_vals) <= self.MAX_MAPPING_CATEGORIES):
            messagebox.showwarning(
                "Invalid Column",
                f"Manual Mapping supports columns with 2 to {self.MAX_MAPPING_CATEGORIES} unique values.",
                parent=self,
            )
            return

        MappingModal(
            parent=self,
            col_name=self.selected_col,
            unique_values=unique_vals,
            on_apply=self._apply_manual_mapping,
        )

    def _apply_manual_mapping(self, mapping_dict):
        """Applies the user-defined {category: number} mapping to the selected column."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        self.df = self.df.copy()
        self.df[self.selected_col] = self.df[self.selected_col].map(mapping_dict)

        self._commit_update()