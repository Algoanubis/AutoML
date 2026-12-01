import math
from tkinter import messagebox
import customtkinter as ctk
import pandas as pd


class NaNModal(ctk.CTkToplevel):
    def __init__(self, parent, df, on_update=None):
        super().__init__(parent)
        self.parent = parent
        self.df = df
        self.on_update = on_update  # Ana ekrandaki veriyi ve tabloyu güncelleyen köprü fonksiyon

        self.selected_col = None
        self.row_widgets = {}  # Hangi satırın seçili olduğunu boyamak için referans sözlüğü

        self.title("NaN İşlemleri Menüsü")
        self.minsize(820, 600)

        self.transient(parent)
        self._build_ui()

        self.after(50, self._resize_and_focus)

    def _resize_and_focus(self):
        """Ana pencerenin %65'i boyutuna getirir, tam ortalar ve öne alır."""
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
        # --- BAŞLIK ---
        header = ctk.CTkLabel(
            self,
            text="NaN İşlemleri Menüsü",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        header.pack(anchor="w", padx=24, pady=(20, 14))

        # --- 1. GENEL ÖZET VE AKSİYON KARTI (Sol: İstatistik | Sağ: 4 Seçenekli Alan) ---
        summary_card = ctk.CTkFrame(self, corner_radius=12, fg_color="#1F2937")
        summary_card.pack(fill="x", padx=24, pady=(0, 16))
        summary_card.grid_columnconfigure(0, weight=1)
        summary_card.grid_columnconfigure(1, weight=1)

        # Sol Taraf: Toplam NaN Satır İstatistiği
        stats_frame = ctk.CTkFrame(summary_card, fg_color="transparent")
        stats_frame.grid(row=0, column=0, sticky="w", padx=18, pady=14)

        ctk.CTkLabel(
            stats_frame,
            text="En Az Bir NaN Değeri Barındıran Toplam Satır Sayısı",
            font=ctk.CTkFont(size=13),
            text_color="#9CA3AF",
        ).pack(anchor="w", pady=(0, 4))

        self.lbl_summary_value = ctk.CTkLabel(
            stats_frame,
            text="",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        self.lbl_summary_value.pack(anchor="w")

        # Sağ Taraf: Sütun Seçilince Açılacak Kontrol Paneli
        self.actions_frame = ctk.CTkFrame(summary_card, fg_color="transparent")
        self.actions_frame.grid(row=0, column=1, sticky="e", padx=18, pady=12)

        self.lbl_selected_info = ctk.CTkLabel(
            self.actions_frame,
            text="İşlem yapmak için aşağıdan bir sütuna tıklayın.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        )
        self.lbl_selected_info.pack(anchor="e", pady=(0, 8))

        # Tüm işlem kontrollerini tutan kapsayıcı (Sütun seçilene kadar gizli durur)
        self.controls_container = ctk.CTkFrame(self.actions_frame, fg_color="transparent")

        # --- SATIR 1: Hızlı Butonlar (Ortalama ile Doldur | NaN Satırlarını Sil) ---
        quick_buttons_row = ctk.CTkFrame(self.controls_container, fg_color="transparent")
        quick_buttons_row.pack(fill="x", pady=(0, 8))
        quick_buttons_row.grid_columnconfigure((0, 1), weight=1)

        self.btn_fill_mean = ctk.CTkButton(
            quick_buttons_row,
            text="Ortalama ile Doldur",
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self._fill_with_mean,
        )
        self.btn_fill_mean.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.btn_drop_nan = ctk.CTkButton(
            quick_buttons_row,
            text="NaN Satırlarını Sil",
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#DC2626",
            hover_color="#B91C1C",
            command=self._drop_selected_nan,
        )
        self.btn_drop_nan.grid(row=0, column=1, padx=0, sticky="ew")

        # --- SATIR 2: 3. Seçenek (Metin / String Değeri ile Doldurma) ---
        str_row = ctk.CTkFrame(self.controls_container, fg_color="transparent")
        str_row.pack(fill="x", pady=(0, 8))

        self.entry_str_fill = ctk.CTkEntry(
            str_row,
            width=220,
            height=34,
            placeholder_text="Boşluklara yazı değeri girin",
            font=ctk.CTkFont(size=12),
        )
        self.entry_str_fill.pack(side="left", padx=(0, 6))
        self.entry_str_fill.bind("<Return>", lambda _e: self._fill_with_string())

        self.btn_fill_str = ctk.CTkButton(
            str_row,
            text="Yazı ile Doldur",
            width=125,
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#7C3AED",
            hover_color="#6D28D9",
            command=self._fill_with_string,
        )
        self.btn_fill_str.pack(side="left")

        # --- SATIR 3: 4. Seçenek (Sayı / Int-Float Değeri ile Doldurma) ---
        num_row = ctk.CTkFrame(self.controls_container, fg_color="transparent")
        num_row.pack(fill="x")

        self.entry_num_fill = ctk.CTkEntry(
            num_row,
            width=220,
            height=34,
            placeholder_text="Boşluğa bir sayı değeri girin",
            font=ctk.CTkFont(size=12),
        )
        self.entry_num_fill.pack(side="left", padx=(0, 6))
        self.entry_num_fill.bind("<Return>", lambda _e: self._fill_with_number())

        self.btn_fill_num = ctk.CTkButton(
            num_row,
            text="Sayı ile Doldur",
            width=125,
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            command=self._fill_with_number,
        )
        self.btn_fill_num.pack(side="left")

        # --- 2. SÜTUN BAZLI NaN DAĞILIMI (Tıklanabilir Liste) ---
        ctk.CTkLabel(
            self,
            text="Sütun Bazlı Eksik Veri (NaN) Sayıları (İşlem için sütuna tıklayın)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(4, 8))

        self.list_frame = ctk.CTkScrollableFrame(self, corner_radius=12)
        self.list_frame.pack(fill="both", expand=True, padx=24, pady=(0, 20))

        # İlk çizim
        self._refresh_summary()
        self._populate_column_list()

    def _is_numeric_column(self, col_name):
        """Sütunun gerçek sayısal (int/float) olup olmadığını kontrol eder (bool hariç)."""
        series = self.df[col_name]
        return (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
        )

    def _refresh_summary(self):
        """Üstteki toplam NaN satır sayısını ve yüzdesini güncel veriye göre yeniler."""
        total_rows = len(self.df)
        nan_row_count = int(self.df.isna().any(axis=1).sum())
        nan_ratio = (nan_row_count / total_rows * 100) if total_rows > 0 else 0.0

        summary_color = "#EF4444" if nan_row_count > 0 else "#10B981"
        self.lbl_summary_value.configure(
            text=f"{nan_row_count} / {total_rows} satır  (%{nan_ratio:.1f})",
            text_color=summary_color,
        )

    def _populate_column_list(self):
        """Sütun listesini temizleyip güncel NaN sayılarıyla yeniden çizer."""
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
            badge_text = f"{nan_count} adet NaN" if nan_count > 0 else "0 (Temiz)"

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
        """Seçili sütunun tipine göre başlık etiketini ve Ortalama butonunu günceller."""
        if not self.selected_col or self.selected_col not in self.df.columns:
            return

        is_numeric = self._is_numeric_column(self.selected_col)
        tip_etiketi = "Sayısal" if is_numeric else "Metin/Kategorik"

        self.lbl_selected_info.configure(
            text=f"Seçili Sütun: {self.selected_col} ({tip_etiketi})",
            text_color="#60A5FA",
            font=ctk.CTkFont(size=13, weight="bold"),
        )

        if is_numeric:
            self.btn_fill_mean.configure(state="normal", fg_color="#2563EB")
        else:
            self.btn_fill_mean.configure(state="disabled", fg_color="#374151")

    def _select_column(self, col_name):
        """Tıklanan sütunu vurgular, tipine göre butonları ayarlar ve kontrol panelini açar."""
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
        """Veri değiştikten sonra ana ekranı, özeti, listeyi ve sütun tipini tek yerden yeniler."""
        if self.on_update:
            self.on_update(self.df)
        self._refresh_summary()
        self._populate_column_list()
        self._update_selected_column_state()

    def _drop_selected_nan(self):
        """1. Seçenek: Seçili sütunda NaN barındıran satırları subset ile siler."""
        if not self.selected_col:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Bilgi",
                f"'{self.selected_col}' sütununda silinecek NaN değer bulunmuyor.",
                parent=self,
            )
            return

        self.df = self.df.dropna(subset=[self.selected_col]).reset_index(drop=True)
        self._commit_update()

    def _fill_with_mean(self):
        """2. Seçenek: Seçili sayısal sütundaki NaN değerlerini ortalama ile doldurur."""
        if not self.selected_col:
            return

        if not self._is_numeric_column(self.selected_col):
            messagebox.showwarning(
                "Uyarı",
                f"'{self.selected_col}' sütunu sayısal değil; ortalama ile doldurulamaz.",
                parent=self,
            )
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Bilgi",
                f"'{self.selected_col}' sütununda doldurulacak NaN değer bulunmuyor.",
                parent=self,
            )
            return

        mean_val = self.df[self.selected_col].mean()
        if pd.isna(mean_val):
            messagebox.showwarning(
                "Uyarı",
                f"'{self.selected_col}' sütununun tamamı boş olduğu için ortalama hesaplanamadı.",
                parent=self,
            )
            return

        self.df = self.df.copy()
        self.df[self.selected_col] = self.df[self.selected_col].fillna(mean_val)
        self._commit_update()

    def _fill_with_string(self):
        """3. Seçenek: Kullanıcının girdiği her şeyi kesin string (str) olarak NaN'lara atar."""
        if not self.selected_col:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Bilgi",
                f"'{self.selected_col}' sütununda doldurulacak NaN değer bulunmuyor.",
                parent=self,
            )
            return

        raw_text = self.entry_str_fill.get()
        if raw_text.strip() == "":
            messagebox.showwarning(
                "Uyarı",
                "Lütfen boşluklara yazılacak bir yazı değeri giriniz.",
                parent=self,
            )
            return

        # Kullanıcı 5 bile yazsa kesinlikle string ("5") olarak saklanır
        str_val = str(raw_text)

        self.df = self.df.copy()
        # Sayısal bir sütuna metin yazarken Pandas tip hatası vermesin diye object'e çeviriyoruz
        if pd.api.types.is_numeric_dtype(self.df[self.selected_col]):
            self.df[self.selected_col] = self.df[self.selected_col].astype(object)

        self.df[self.selected_col] = self.df[self.selected_col].fillna(str_val)
        self.entry_str_fill.delete(0, "end")
        self._commit_update()

    def _fill_with_number(self):
        """4. Seçenek: Girdide '.' veya ',' varsa float, yoksa int olarak NaN'lara atar."""
        if not self.selected_col:
            return

        nan_count = int(self.df[self.selected_col].isna().sum())
        if nan_count == 0:
            messagebox.showinfo(
                "Bilgi",
                f"'{self.selected_col}' sütununda doldurulacak NaN değer bulunmuyor.",
                parent=self,
            )
            return

        raw_text = self.entry_num_fill.get().strip()
        if not raw_text:
            messagebox.showwarning(
                "Uyarı",
                "Lütfen boşluğa yazılacak bir sayı değeri giriniz.",
                parent=self,
            )
            return

        # Nokta veya virgül kontrolü: varsa float, yoksa int
        try:
            if "." in raw_text or "," in raw_text:
                parsed_val = float(raw_text.replace(",", "."))
                if math.isnan(parsed_val) or math.isinf(parsed_val):
                    raise ValueError
            else:
                parsed_val = int(raw_text)
        except ValueError:
            messagebox.showwarning(
                "Geçersiz Girdi",
                "Lütfen sayı değeri giriniz.",
                parent=self,
            )
            return

        self.df = self.df.copy()
        self.df[self.selected_col] = self.df[self.selected_col].fillna(parsed_val)
        self.entry_num_fill.delete(0, "end")
        self._commit_update()