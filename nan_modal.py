import math
from tkinter import messagebox
import customtkinter as ctk
import pandas as pd


class NaNModal(ctk.CTkToplevel):
    """Modal window for inspecting and handling missing (NaN) values per column."""

    def __init__(self, parent, df, on_update=None):
        super().__init__(parent)
        self.parent = parent
        self.df = df
        self.on_update = on_update  # Callback to sync working_df and preview table

        self.selected_col = None
        self.row_widgets = {}  # Tracks row widgets for active selection highlight

        self.title("Missing Values (NaN) Settings")
        self.minsize(820, 600)

        self.transient(parent)
        self._build_ui()

        self.after(50, self._resize_and_focus)

    def _resize_and_focus(self):
        """Sizes the modal to 65% of the parent window, centers it, and grabs focus."""
        parent_w = self.parent.winfo_width()
        parent_h = self.parent.winfo_height()
        parent_x = self.parent.winfo_rootx()
        parent_y = self.parent.winfo_rooty()

        modal_w = max(int(parent_w * 0.65), 820)
        modal_h = max(int(parent_h * 0.70), 600)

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
        # --- HEADER ---
        header = ctk.CTkLabel(
            self,
            text="Missing Values (NaN) Settings",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        header.pack(anchor="w", padx=24, pady=(20, 14))

        # --- 1. SUMMARY & ACTION CARD ---
        summary_card = ctk.CTkFrame(self, corner_radius=12, fg_color="#1F2937")
        summary_card.pack(fill="x", padx=24, pady=(0, 16))
        summary_card.grid_columnconfigure(0, weight=1)
        summary_card.grid_columnconfigure(1, weight=1)

        # Left: Total rows containing at least one NaN
        stats_frame = ctk.CTkFrame(summary_card, fg_color="transparent")
        stats_frame.grid(row=0, column=0, sticky="w", padx=18, pady=14)

        ctk.CTkLabel(
            stats_frame,
            text="Total Rows Containing at Least One NaN Value",
            font=ctk.CTkFont(size=13),
            text_color="#9CA3AF",
        ).pack(anchor="w", pady=(0, 4))

        self.lbl_summary_value = ctk.CTkLabel(
            stats_frame,
            text="",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        self.lbl_summary_value.pack(anchor="w")

        # Right: Column action controls
        self.actions_frame = ctk.CTkFrame(summary_card, fg_color="transparent")
        self.actions_frame.grid(row=0, column=1, sticky="e", padx=18, pady=12)

        self.lbl_selected_info = ctk.CTkLabel(
            self.actions_frame,
            text="Click a column below to manage its missing values.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        )
        self.lbl_selected_info.pack(anchor="e", pady=(0, 8))

        # Action controls container (hidden until a column is selected)
        self.controls_container = ctk.CTkFrame(self.actions_frame, fg_color="transparent")

        # Row 1: Quick actions (Fill with Mean | Drop NaN Rows)
        quick_buttons_row = ctk.CTkFrame(self.controls_container, fg_color="transparent")
        quick_buttons_row.pack(fill="x", pady=(0, 8))
        quick_buttons_row.grid_columnconfigure((0, 1), weight=1)

        self.btn_fill_mean = ctk.CTkButton(
            quick_buttons_row,
            text="Fill with Mean",
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self._fill_with_mean,
        )
        self.btn_fill_mean.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.btn_drop_nan = ctk.CTkButton(
            quick_buttons_row,
            text="Drop NaN Rows",
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#DC2626",
            hover_color="#B91C1C",
            command=self._drop_selected_nan,
        )
        self.btn_drop_nan.grid(row=0, column=1, padx=0, sticky="ew")

        # Row 2: Fill with custom text/string
        str_row = ctk.CTkFrame(self.controls_container, fg_color="transparent")
        str_row.pack(fill="x", pady=(0, 8))

        self.entry_str_fill = ctk.CTkEntry(
            str_row,
            width=220,
            height=34,
            placeholder_text="Enter text value for NaNs",
            font=ctk.CTkFont(size=12),
        )
        self.entry_str_fill.pack(side="left", padx=(0, 6))
        self.entry_str_fill.bind("<Return>", lambda _e: self._fill_with_string())

        self.btn_fill_str = ctk.CTkButton(
            str_row,
            text="Fill with Text",
            width=125,
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#7C3AED",
            hover_color="#6D28D9",
            command=self._fill_with_string,
        )
        self.btn_fill_str.pack(side="left")

        # Row 3: Fill with custom numeric value (int/float)
        num_row = ctk.CTkFrame(self.controls_container, fg_color="transparent")
        num_row.pack(fill="x")

        self.entry_num_fill = ctk.CTkEntry(
            num_row,
            width=220,
            height=34,
            placeholder_text="Enter numeric value for NaNs",
            font=ctk.CTkFont(size=12),
        )
        self.entry_num_fill.pack(side="left", padx=(0, 6))
        self.entry_num_fill.bind("<Return>", lambda _e: self._fill_with_number())

        self.btn_fill_num = ctk.CTkButton(
            num_row,
            text="Fill with Number",
            width=125,
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            command=self._fill_with_number,
        )
        self.btn_fill_num.pack(side="left")

        # --- 2. COLUMN-LEVEL NaN DISTRIBUTION LIST ---
        ctk.CTkLabel(
            self,
            text="Missing Values (NaN) by Column (Click a column to edit)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(4, 8))

        self.list_frame = ctk.CTkScrollableFrame(self, corner_radius=12)
        self.list_frame.pack(fill="both", expand=True, padx=24, pady=(0, 20))

        self._refresh_summary()
        self._populate_column_list()

    def _is_numeric_column(self, col_name):
        """Checks whether a column is truly numeric (int/float, excluding bool)."""
        series = self.df[col_name]
        return (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        )

    def _refresh_summary(self):
        """Updates the top summary counter and percentage of rows with NaNs."""
        total_rows = len(self.df)
        nan_row_count = int(self.df.isna().any(axis=1).sum())
        nan_ratio = (nan_row_count / total_rows * 100) if total_rows > 0 else 0.0

        summary_color = "#EF4444" if nan_row_count > 0 else "#10B981"
        self.lbl_summary_value.configure(
            text=f"{nan_row_count} / {total_rows} rows  ({nan_ratio:.1f}%)",
            text_color=summary_color,
        )

    def _populate_column_list(self):
        """Rebuilds the scrollable column list with current NaN counts."""
        for widget in self.list_frame.winfo_children():
            widget.destroy()
        self.row_widgets.clear()

        col_nan_counts = self.df.isna().sum()

        for col_name, nan_count in col_nan_counts.items():
            nan_count = int(nan_count)
            is_selected = col_name == self.selected_col

            row_box = ctk.CTkFrame(
                self.list_frame,
                corner_radius=8,
                fg_color="#1E293B" if is_selected else "#262626",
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

            badge_color = "#F59E0B" if nan_count > 0 else "#10B981"
            badge_text = f"{nan_count} NaNs" if nan_count > 0 else "0 (Clean)"

            lbl_badge = ctk.CTkLabel(
                row_box,
                text=badge_text,
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color=badge_color,
                anchor="e",
                cursor="hand2",
            )
            lbl_badge.pack(side="right", padx=14, pady=10)

            for w in (row_box, lbl_name, lbl_badge):
                w.bind("<Button-1>", lambda _e, c=col_name: self._select_column(c))

            self.row_widgets[col_name] = row_box

    def _update_selected_column_state(self):
        """Updates the selected column label and enables/disables the Mean button."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        is_numeric = self._is_numeric_column(self.selected_col)
        dtype_label = "Numeric" if is_numeric else "Text / Categorical"

        self.lbl_selected_info.configure(
            text=f"Selected Column: {self.selected_col} ({dtype_label})",
            text_color="#60A5FA",
            font=ctk.CTkFont(size=13, weight="bold"),
        )

        if is_numeric:
            self.btn_fill_mean.configure(state="normal", fg_color="#2563EB")
        else:
            self.btn_fill_mean.configure(state="disabled", fg_color="#374151")

    def _select_column(self, col_name):
        """Highlights the clicked column and reveals the action controls."""
        if self.selected_col in self.row_widgets:
            self.row_widgets[self.selected_col].configure(
                fg_color="#262626", border_width=0
            )

        self.selected_col = col_name

        if col_name in self.row_widgets:
            self.row_widgets[col_name].configure(
                fg_color="#1E293B", border_width=2, border_color="#3B82F6"
            )

        self._update_selected_column_state()

        if not self.controls_container.winfo_ismapped():
            self.controls_container.pack(anchor="e")

    def _commit_update(self):
        """Syncs changes back to the main window and refreshes modal UI."""
        if self.on_update:
            self.on_update(self.df)
        self._refresh_summary()
        self._populate_column_list()
        self._update_selected_column_state()

    def _drop_selected_nan(self):
        """Drops rows where the selected column has a NaN value."""
        if not self.selected_col:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Info",
                f"Column '{self.selected_col}' has no missing (NaN) values to drop.",
                parent=self,
            )
            return

        self.df = self.df.dropna(subset=[self.selected_col]).reset_index(drop=True)
        self._commit_update()

    def _fill_with_mean(self):
        """Fills missing values in the selected numeric column with its mean."""
        if not self.selected_col:
            return

        if not self._is_numeric_column(self.selected_col):
            messagebox.showwarning(
                "Warning",
                f"Column '{self.selected_col}' is not numeric and cannot be filled with mean.",
                parent=self,
            )
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Info",
                f"Column '{self.selected_col}' has no missing (NaN) values to fill.",
                parent=self,
            )
            return

        mean_val = self.df[self.selected_col].mean()
        if pd.isna(mean_val):
            messagebox.showwarning(
                "Warning",
                f"Column '{self.selected_col}' is completely empty; mean cannot be computed.",
                parent=self,
            )
            return

        self.df = self.df.copy()
        self.df[self.selected_col] = self.df[self.selected_col].fillna(mean_val)
        self._commit_update()

    def _fill_with_string(self):
        """Fills missing values strictly as string (str) values."""
        if not self.selected_col:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Info",
                f"Column '{self.selected_col}' has no missing (NaN) values to fill.",
                parent=self,
            )
            return

        raw_text = self.entry_str_fill.get()
        if raw_text.strip() == "":
            messagebox.showwarning(
                "Warning",
                "Please enter a text value to fill missing cells.",
                parent=self,
            )
            return

        str_val = str(raw_text)

        self.df = self.df.copy()
        if pd.api.types.is_numeric_dtype(self.df[self.selected_col]):
            self.df[self.selected_col] = self.df[self.selected_col].astype(object)

        self.df[self.selected_col] = self.df[self.selected_col].fillna(str_val)
        self.entry_str_fill.delete(0, "end")
        self._commit_update()

    def _fill_with_number(self):
        """Fills missing values with a parsed int or float number."""
        if not self.selected_col:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Info",
                f"Column '{self.selected_col}' has no missing (NaN) values to fill.",
                parent=self,
            )
            return

        raw_text = self.entry_num_fill.get().strip()
        if not raw_text:
            messagebox.showwarning(
                "Warning",
                "Please enter a numeric value to fill missing cells.",
                parent=self,
            )
            return

        try:
            if "." in raw_text or "," in raw_text:
                parsed_val = float(raw_text.replace(",", "."))
                if math.isnan(parsed_val) or math.isinf(parsed_val):
                    raise ValueError
            else:
                parsed_val = int(raw_text)
        except ValueError:
            messagebox.showwarning(
                "Invalid Input",
                "Please enter a valid numeric value.",
                parent=self,
            )
            return

        self.df = self.df.copy()
        self.df[self.selected_col] = self.df[self.selected_col].fillna(parsed_val)
        self.entry_num_fill.delete(0, "end")
        self._commit_update()