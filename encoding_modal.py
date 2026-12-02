import math
from tkinter import messagebox
import customtkinter as ctk
import pandas as pd
from sklearn.preprocessing import LabelEncoder


class MappingModal(ctk.CTkToplevel):
    """Seçili sütundaki benzersiz değerlere kullanıcının manuel sayı atamasını sağlayan alt pencere."""

    def __init__(self, parent, col_name, unique_values, on_apply):
        super().__init__(parent)
        self.parent = parent
        self.col_name = col_name
        self.unique_values = unique_values
        self.on_apply = on_apply
        self.entry_widgets = {}  # {orijinal_deger: CTkEntry}

        self.title(f"Manuel Mapping — {col_name}")
        self.minsize(520, 440)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._close_modal)

        self._build_ui()
        self.after(50, self._resize_and_focus)

    def _resize_and_focus(self):
        """Üst modal pencerenin ortasına hizalar ve odağı alır."""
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
        """Alt pencereyi kapatırken odağı üstteki EncodingModal penceresine geri verir."""
        self.destroy()
        if self.parent.winfo_exists():
            self.parent.lift()
            self.parent.focus_force()
            try:
                self.parent.grab_set()
            except Exception:
                pass

    def _build_ui(self):
        # --- BAŞLIK ---
        header = ctk.CTkLabel(
            self,
            text=f"Manuel Mapping: '{self.col_name}'",
            font=ctk.CTkFont(size=19, weight="bold"),
        )
        header.pack(anchor="w", padx=22, pady=(18, 4))

        sub = ctk.CTkLabel(
            self,
            text="Her kategori için karşılık gelen sayısal değeri girin (Örn: Low -> 0, Medium -> 1, High -> 2).",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        )
        sub.pack(anchor="w", padx=22, pady=(0, 12))

        # --- TABLO SÜTUN BAŞLIKLARI ---
        col_headers = ctk.CTkFrame(self, corner_radius=8, fg_color="#1F2937")
        col_headers.pack(fill="x", padx=22, pady=(0, 6))
        col_headers.grid_columnconfigure(0, weight=1)
        col_headers.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            col_headers,
            text="Sütundaki Değerler",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#60A5FA",
        ).grid(row=0, column=0, sticky="w", padx=16, pady=10)

        ctk.CTkLabel(
            col_headers,
            text="Değiştirilecek Değerler",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#34D399",
        ).grid(row=0, column=1, sticky="e", padx=16, pady=10)

        # --- SAĞ ALT AKSİYON BARI (Önce pack ediyoruz ki alta sabitlensin) ---
        bottom_bar = ctk.CTkFrame(self, fg_color="transparent")
        bottom_bar.pack(side="bottom", fill="x", padx=22, pady=(10, 18))

        btn_cancel = ctk.CTkButton(
            bottom_bar,
            text="İptal",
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
            text="✓ Mapping'i Uygula",
            width=180,
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            command=self._submit_mapping,
        )
        btn_apply.pack(side="right")

        # --- ORTA ALAN: DEĞER -> SAYI GİRİŞ SATIRLARI ---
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
                placeholder_text="Bir sayı giriniz",
                font=ctk.CTkFont(size=13),
            )
            entry.grid(row=0, column=1, sticky="e", padx=14, pady=8)
            entry.bind("<Return>", lambda _e: self._submit_mapping())

            self.entry_widgets[val] = entry

    def _submit_mapping(self):
        """Tüm kutuların dolu ve geçerli sayı olduğunu doğrulayıp sözlüğü üst pencereye yollar."""
        mapping_dict = {}

        for orig_val, entry in self.entry_widgets.items():
            raw_text = entry.get().strip()
            if not raw_text:
                messagebox.showwarning(
                    "Eksik Değer",
                    f"'{orig_val}' değeri için bir sayı girmediniz.\n"
                    "Hiçbir satırın NaN'a dönüşmemesi için tüm kutuları doldurmalısınız.",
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
                    "Geçersiz Sayı",
                    f"'{orig_val}' için girdiğiniz '{raw_text}' geçerli bir sayı değil.",
                    parent=self,
                )
                entry.focus_set()
                return

            mapping_dict[orig_val] = parsed_num

        self._close_modal()
        self.on_apply(mapping_dict)


class EncodingModal(ctk.CTkToplevel):
    MAX_ONEHOT_CATEGORIES = 20   # Sütun patlamasını önleyen One-Hot sınırı
    MAX_MAPPING_CATEGORIES = 40  # Alt pencerede kutu taşmasını önleyen Mapping sınırı

    def __init__(self, parent, df, on_update=None):
        super().__init__(parent)
        self.parent = parent
        self.df = df
        self.on_update = on_update  # 2. sahnedeki tabloyu ve raw_df'i güncelleyecek köprü

        self.selected_col = None
        self.row_widgets = {}  # Seçilen sütun satırını mavi boyamak için referanslar
        self.var_drop_first = ctk.BooleanVar(value=False)

        self.title("Mapping & Encoding Menüsü")
        self.minsize(960, 560)

        self.transient(parent)
        self._build_ui()

        self.after(50, self._resize_and_focus)

    def _resize_and_focus(self):
        """Ana pencerenin %60'ı boyutuna getirir, tam ortalar ve odağı kilitler."""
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
        # --- ÜST BAR (Sol: Başlık | Sağ: Seçili Sütun Değerleri & Öneri Kartı) ---
        top_bar = ctk.CTkFrame(self, fg_color="transparent")
        top_bar.pack(fill="x", padx=24, pady=(20, 12))
        top_bar.grid_columnconfigure(0, weight=1)
        top_bar.grid_columnconfigure(1, weight=1)

        header = ctk.CTkLabel(
            top_bar,
            text="Mapping & Encoding Menüsü",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        header.grid(row=0, column=0, sticky="nw", pady=(4, 0))

        preview_card = ctk.CTkFrame(top_bar, corner_radius=10, fg_color="#1F2937")
        preview_card.grid(row=0, column=1, sticky="ew")

        self.lbl_preview_title = ctk.CTkLabel(
            preview_card,
            text="Seçili Sütun: -",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#9CA3AF",
            anchor="w",
        )
        self.lbl_preview_title.pack(anchor="w", padx=14, pady=(10, 2))

        self.lbl_preview_values = ctk.CTkLabel(
            preview_card,
            text="İçeriğini görmek için aşağıdan bir sütuna tıklayın.",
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

        # --- SOL ALT İŞLEM BUTONLARI BARI ---
        bottom_bar = ctk.CTkFrame(self, fg_color="transparent")
        bottom_bar.pack(side="bottom", fill="x", padx=24, pady=(10, 20))

        self.btn_drop_col = ctk.CTkButton(
            bottom_bar,
            text="🗑️ Seçilen Sütunu Sil",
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
            text="Manuel Mapping",
            height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#374151",
            hover_color="#047857",
            state="disabled",
            command=self._open_mapping_modal,
        )
        self.btn_manual_map.pack(side="left")

        # --- ORTA ALAN: KATEGORİK SÜTUN LİSTESİ ---
        ctk.CTkLabel(
            self,
            text="Kategorik / Metin Sütunları (İşlem için bir sütuna tıklayın)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(4, 8))

        self.list_frame = ctk.CTkScrollableFrame(self, corner_radius=12)
        self.list_frame.pack(fill="both", expand=True, padx=24, pady=(0, 6))

        self._populate_column_list()

    def _get_categorical_columns(self):
        """Güncel df içindeki sadece object, string ve category tipindeki sütunları döndürür."""
        return self.df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

    def _populate_column_list(self):
        """Kategorik sütunları alt alta çizer; sağ tarafa benzersiz değer sayısını yazar."""
        for widget in self.list_frame.winfo_children():
            widget.destroy()
        self.row_widgets.clear()

        cat_cols = self._get_categorical_columns()

        if not cat_cols:
            lbl_empty = ctk.CTkLabel(
                self.list_frame,
                text="Tüm sütunlar zaten sayısal, encoding gerekmiyor.",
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
                text=f"{unique_count} benzersiz değer",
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
        """Tıklanan sütunu mavi vurgular, önizlemeyi ve alt buton durumlarını günceller."""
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
        """Seçili sütuna ve benzersiz değer sayısına göre alt butonları açar veya kilitler."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            self.btn_drop_col.configure(state="disabled", fg_color="#374151")
            self.btn_label_encode.configure(state="disabled", fg_color="#374151")
            self.btn_onehot_encode.configure(state="disabled", fg_color="#374151")
            self.chk_drop_first.configure(state="disabled")
            self.btn_manual_map.configure(state="disabled", fg_color="#374151")
            return

        # Sütun seçiliyse silme butonu her zaman aktif
        self.btn_drop_col.configure(state="normal", fg_color="#DC2626")

        unique_count = int(self.df[self.selected_col].nunique(dropna=True))

        # Label Encoding: Sadece tam 2 benzersiz değer (binary)
        if unique_count == 2:
            self.btn_label_encode.configure(state="normal", fg_color="#2563EB")
        else:
            self.btn_label_encode.configure(state="disabled", fg_color="#374151")

        # One-Hot Encoding: 3 ile 20 (dahil) arası benzersiz değer
        if 3 <= unique_count <= self.MAX_ONEHOT_CATEGORIES:
            self.btn_onehot_encode.configure(state="normal", fg_color="#7C3AED")
            self.chk_drop_first.configure(state="normal")
        else:
            self.btn_onehot_encode.configure(state="disabled", fg_color="#374151")
            self.chk_drop_first.configure(state="disabled")

        # Manuel Mapping: 2 ile 40 (dahil) arası benzersiz değer
        if 2 <= unique_count <= self.MAX_MAPPING_CATEGORIES:
            self.btn_manual_map.configure(state="normal", fg_color="#059669")
        else:
            self.btn_manual_map.configure(state="disabled", fg_color="#374151")

    def _update_preview_panel(self):
        """Sağ üst panelde seçili sütunun benzersiz değerlerini ve uygun encoding önerisini gösterir."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            self.lbl_preview_title.configure(text="Seçili Sütun: -", text_color="#9CA3AF")
            self.lbl_preview_values.configure(
                text="İçeriğini görmek için aşağıdan bir sütuna tıklayın."
            )
            self.lbl_recommendation.configure(text="")
            return

        unique_vals = self.df[self.selected_col].dropna().unique().tolist()
        unique_count = len(unique_vals)

        if unique_count <= 8:
            vals_text = f"Değerler: {unique_vals}"
        else:
            vals_text = f"Değerler: {unique_vals[:8]} ... (+{unique_count - 8} değer daha)"

        self.lbl_preview_title.configure(
            text=f"Seçili Sütun: {self.selected_col} ({unique_count} farklı değer)",
            text_color="#60A5FA",
        )
        self.lbl_preview_values.configure(text=vals_text)

        if unique_count == 2:
            self.lbl_recommendation.configure(
                text="Öneri: Sadece 2 değer var — Label Encoding (0/1) veya Manuel Mapping kullanabilirsiniz.",
                text_color="#38BDF8",
            )
        elif 3 <= unique_count <= self.MAX_ONEHOT_CATEGORIES:
            self.lbl_recommendation.configure(
                text="Öneri: 3-20 değer var — Sırasız ise One-Hot Encoding, sıralı ise Manuel Mapping yapın.",
                text_color="#FBBF24",
            )
        elif self.MAX_ONEHOT_CATEGORIES < unique_count <= self.MAX_MAPPING_CATEGORIES:
            self.lbl_recommendation.configure(
                text=f"Bilgi: {self.MAX_ONEHOT_CATEGORIES}'den fazla değer var (One-Hot kapalı) — Sadece Manuel Mapping (maks. {self.MAX_MAPPING_CATEGORIES}) veya Sütunu Sil kullanabilirsiniz.",
                text_color="#FB923C",
            )
        elif unique_count > self.MAX_MAPPING_CATEGORIES:
            self.lbl_recommendation.configure(
                text=f"Uyarı: {self.MAX_MAPPING_CATEGORIES}'tan fazla benzersiz değer var — ID/isim sütunuysa silebilirsiniz.",
                text_color="#EF4444",
            )
        else:
            self.lbl_recommendation.configure(
                text="Öneri: Tek benzersiz değer var (sabit sütun) — Model için gereksizse silebilirsiniz.",
                text_color="#9CA3AF",
            )

    def _commit_update(self):
        """Veri değiştikten sonra seçimi sıfırlar, ana tabloyu ve modal listesini yeniler."""
        self.selected_col = None
        self._update_action_buttons()
        self._update_preview_panel()

        if self.on_update:
            self.on_update(self.df)

        self._populate_column_list()

    def _drop_selected_column(self):
        """Seçilen sütunu DataFrame'den siler."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        if len(self.df.columns) <= 1:
            messagebox.showwarning(
                "Uyarı",
                "Veri setindeki son sütun silinemez.",
                parent=self,
            )
            return

        self.df = self.df.drop(columns=[self.selected_col]).copy()
        self._commit_update()

    def _apply_label_encoding(self):
        """Seçili binary (2 değerli) sütunu LabelEncoder ile 0/1 tam sayılarına çevirir."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count > 0:
            messagebox.showwarning(
                "Eksik Veri (NaN) Uyarısı",
                f"'{self.selected_col}' sütununda {nan_count} adet NaN değer bulunuyor.\n"
                "Label Encoding uygulamadan önce lütfen NaN Ayarları menüsünden eksik verileri temizleyin.",
                parent=self,
            )
            return

        unique_count = int(self.df[self.selected_col].nunique(dropna=True))
        if unique_count != 2:
            messagebox.showwarning(
                "Uygunsuz Sütun",
                "Label Encoding sadece tam olarak 2 farklı değer içeren (binary) sütunlara uygulanabilir.",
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
        """Seçili nominal (3-20 değerli) sütunu pd.get_dummies ile 0/1 sütunlarına böler."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        if hasattr(self.parent, "frames") and "preprocess" in self.parent.frames:
            active_target = self.parent.frames["preprocess"].combo_target.get()
            if self.selected_col == active_target:
                messagebox.showwarning(
                    "Hedef Sütun Uyarısı",
                    f"'{self.selected_col}' şu an Target Column (Hedef Sütun) olarak seçili.\n"
                    "Hedef sütuna One-Hot Encoding uygulanamaz; önce farklı bir hedef seçin.",
                    parent=self,
                )
                return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count > 0:
            messagebox.showwarning(
                "Eksik Veri (NaN) Uyarısı",
                f"'{self.selected_col}' sütununda {nan_count} adet NaN değer bulunuyor.\n"
                "One-Hot Encoding uygulamadan önce lütfen NaN Ayarları menüsünden eksik verileri temizleyin.",
                parent=self,
            )
            return

        unique_count = int(self.df[self.selected_col].nunique(dropna=True))
        if unique_count < 3:
            messagebox.showwarning(
                "Uygunsuz Sütun",
                "One-Hot Encoding en az 3 farklı değer içeren sütunlar için kullanılır.\n"
                "2 değerli sütunlarda Label Encoding (0/1) kullanabilirsiniz.",
                parent=self,
            )
            return

        if unique_count > self.MAX_ONEHOT_CATEGORIES:
            messagebox.showwarning(
                "Çok Fazla Kategori",
                f"'{self.selected_col}' sütununda {unique_count} farklı değer var.\n"
                f"Üst sınır {self.MAX_ONEHOT_CATEGORIES} olduğu için One-Hot Encoding uygulanamaz.",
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
        """Seçili sütun için Manuel Mapping alt penceresini açar."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count > 0:
            messagebox.showwarning(
                "Eksik Veri (NaN) Uyarısı",
                f"'{self.selected_col}' sütununda {nan_count} adet NaN değer bulunuyor.\n"
                "Manuel Mapping uygulamadan önce lütfen NaN Ayarları menüsünden eksik verileri temizleyin.",
                parent=self,
            )
            return

        unique_vals = self.df[self.selected_col].dropna().unique().tolist()
        if not (2 <= len(unique_vals) <= self.MAX_MAPPING_CATEGORIES):
            messagebox.showwarning(
                "Uygunsuz Sütun",
                f"Manuel Mapping sadece 2 ile {self.MAX_MAPPING_CATEGORIES} arasında benzersiz değere sahip sütunlar için kullanılabilir.",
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
        """MappingModal'dan gelen {kategori: sayı} sözlüğünü seçili sütuna uygular."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        self.df = self.df.copy()
        self.df[self.selected_col] = self.df[self.selected_col].map(mapping_dict)

        self._commit_update()