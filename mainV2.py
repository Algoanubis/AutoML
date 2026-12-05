import os
import tkinter as tk
import joblib
import pandas as pd
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk
from data_processor import prepare_dataframe
from models_classification import train_classification_model
from models_regression import train_regression_model
from nan_modal import NaNModal
from encoding_modal import EncodingModal


# =============================================================================
# ANA KONTROLCÜ PENCERE (Sadece sahneleri yönetir, kendi içinde buton yoktur)
# =============================================================================
class AutoMLAppV2(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("AutoML Studio Pro - V2.0 Prototype")
        self.minsize(1050, 680)  # Kullanıcı tam ekrandan çıkarsa pencere çok küçülmesin
        self.selected_file_path = None
        self.original_df = None  # Dokunulmaz orijinal yedek
        self.working_df = None   # Üzerinde işlem yapılacak aktif kopya

        # 3 sahneyi tek seferde oluşturup sözlükte saklıyoruz
        self.frames = {
            "upload": UploadFrame(parent=self, controller=self),
            "preprocess": PreprocessFrame(parent=self, controller=self),
            "train": TrainingFrame(parent=self, controller=self),
        }

        self.current_frame = None
        self.show_frame("upload")

        # Pencere çizilir çizilmez tam ekran (maximized) yap
        self.after(0, self._maximize_window)

    def _maximize_window(self):
        """Windows ve Linux uyumlu şekilde pencereyi ekranı kaplayacak hale getirir."""
        try:
            self.state("zoomed")  # Windows / macOS
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)  # Linux (X11)
            except tk.TclError:
                # Her iki yöntem de desteklenmezse ekran çözünürlüğüne oturt
                w = self.winfo_screenwidth()
                h = self.winfo_screenheight()
                self.geometry(f"{w}x{h}+0+0")

    def show_frame(self, frame_name):
        """Eski sahneyi gizler, yeni sahneyi gösterir (boyut artık hiç değişmez)."""
        if self.current_frame is not None:
            self.current_frame.pack_forget()

        self.current_frame = self.frames[frame_name]
        self.current_frame.pack(fill="both", expand=True)

# =============================================================================
# SAHNE 1: DOSYA YÜKLEME EKRANI (Küçük ve Sade)
# =============================================================================
class UploadFrame(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller

        # İçeriği pencerenin tam ortasına almak için kapsayıcı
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
            text="Başlamak için bir CSV veya Excel veri seti seçin.",
            font=ctk.CTkFont(size=14),
            text_color="#9CA3AF",
        )
        subtitle.pack(pady=(0, 28))

        self.btn_select = ctk.CTkButton(
            center_box,
            text="📂 Select Data File (.csv / .xlsx)",
            width=300,
            height=58,
            font=ctk.CTkFont(size=16, weight="bold"),
            fg_color="#27ae60",
            hover_color="#2ecc71",
            command=self.select_file,
        )
        self.btn_select.pack()

    def select_file(self):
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
            messagebox.showerror("Okuma Hatası", f"Dosya okunamadı:\n{e}")
            return

        self.controller.selected_file_path = file_path
        self.controller.original_df = df.copy()
        self.controller.working_df = df.copy()

        file_name = os.path.basename(file_path)
        self.controller.frames["preprocess"].load_data(file_name, self.controller.working_df)
        self.controller.show_frame("preprocess")


# =============================================================================
# SAHNE 2: VERİ İŞLEME VE ÖNİZLEME EKRANI (Ters T Düzeni)
# =============================================================================
class PreprocessFrame(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller

        # --- ÜST BAR (Geri Dön Butonu + Seçili Dosya Adı) ---
        top_bar = ctk.CTkFrame(self, height=50, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=(14, 6))

        btn_back = ctk.CTkButton(
            top_bar,
            text="← Geri Dön",
            width=110,
            height=34,
            fg_color="#374151",
            hover_color="#4B5563",
            command=lambda: self.controller.show_frame("upload"),
        )
        btn_back.pack(side="left")

        self.lbl_file = ctk.CTkLabel(
            top_bar,
            text="Veri Ön İşleme | Dosya: -",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.lbl_file.pack(side="left", padx=20)

        self.btn_reset = ctk.CTkButton(
            top_bar,
            text="↺ Veriyi Sıfırla (Reset)",
            width=180,
            height=34,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#B45309",
            hover_color="#92400E",
            command=self.reset_data,
        )
        self.btn_reset.pack(side="right")

        # --- TERS T (⊥) ANA IZGARASI ---
        # Satır 0: Üst Sol (İşlemler) ve Üst Sağ (Tablo Önizleme) -> genişler
        # Satır 1: Alt Bar (Target Seçimi + Eğitime Geç) -> sabit yükseklik
        content_grid = ctk.CTkFrame(self, fg_color="transparent")
        content_grid.pack(fill="both", expand=True, padx=20, pady=(6, 18))

        content_grid.grid_rowconfigure(0, weight=1)
        content_grid.grid_rowconfigure(1, weight=0)
        content_grid.grid_columnconfigure(0, weight=1, minsize=310)  # Sol panel
        content_grid.grid_columnconfigure(1, weight=3)               # Sağ panel (Tablo daha geniş)

        # ---------------------------------------------------------------------
        # SOL ÜST PANEL: NaN ve Mapping/Encoding Seçenekleri
        # ---------------------------------------------------------------------
        left_panel = ctk.CTkFrame(content_grid, corner_radius=12)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 12))

        ctk.CTkLabel(
            left_panel,
            text="Veri Düzenleme Araçları",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(18, 14))

        # 1. Seçenek Kartı: NaN İşlemleri
        nan_card = ctk.CTkFrame(left_panel, corner_radius=10, fg_color="#1F2937")
        nan_card.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkLabel(
            nan_card,
            text="1. Eksik Veri (NaN) İşlemleri",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 4))

        ctk.CTkLabel(
            nan_card,
            text="Boş hücreleri silme veya doldurma ayarları.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        ).pack(anchor="w", padx=14, pady=(0, 10))

        ctk.CTkButton(
            nan_card,
            text="NaN Ayarlarını Aç",
            height=36,
            command=self.open_nan_modal,
        ).pack(fill="x", padx=14, pady=(0, 14))
        # 2. Seçenek Kartı: Mapping / Encoding
        enc_card = ctk.CTkFrame(left_panel, corner_radius=10, fg_color="#1F2937")
        enc_card.pack(fill="x", padx=16, pady=(0, 14))

        ctk.CTkLabel(
            enc_card,
            text="2. Mapping & Encoding",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 4))

        ctk.CTkLabel(
            enc_card,
            text="Kategorik sütunları sayısala çevirme ayarları.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
        ).pack(anchor="w", padx=14, pady=(0, 10))

        ctk.CTkButton(
            enc_card,
            text="Mapping / Encoding Aç",
            height=36,
            command=self.open_encoding_modal,
        ).pack(fill="x", padx=14, pady=(0, 14))

        # ---------------------------------------------------------------------
        # SAĞ ÜST PANEL: Tablo Önizleme (İlk 20 Satır - Dark ttk.Treeview)
        # ---------------------------------------------------------------------
        right_panel = ctk.CTkFrame(content_grid, corner_radius=12)
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(10, 0), pady=(0, 12))

        ctk.CTkLabel(
            right_panel,
            text="Veri Önizleme (İlk 50 Satır)",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(16, 10))

        table_container = ctk.CTkFrame(right_panel, fg_color="transparent")
        table_container.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        self._setup_dark_treeview(table_container)

        # ---------------------------------------------------------------------
        # ALT PANEL (Ters T Tabanı): Target Sütunu + Eğitime Geç Butonu
        # ---------------------------------------------------------------------
        bottom_bar = ctk.CTkFrame(content_grid, corner_radius=12, height=80)
        bottom_bar.grid(row=1, column=0, columnspan=2, sticky="ew")

        ctk.CTkLabel(
            bottom_bar,
            text="Target Column:",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(side="left", padx=(20, 12), pady=18)

        self.combo_target = ctk.CTkOptionMenu(
            bottom_bar,
            width=300,
            height=40,
            font=ctk.CTkFont(size=14),
            values=["Survived", "Age", "Fare", "Embarked"],  # Şimdilik örnek sütunlar
        )
        self.combo_target.pack(side="left", pady=18)

        # Target seçiminin hemen sağına alt alta CSV ve Excel dışa aktarma butonları
        export_box = ctk.CTkFrame(bottom_bar, fg_color="transparent")
        export_box.pack(side="left", padx=(18, 0), pady=10)

        self.btn_export_csv = ctk.CTkButton(
            export_box,
            text="📄 CSV Olarak Dışa Aktar",
            width=180,
            height=26,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#0D9488",
            hover_color="#0F766E",
            command=lambda: self.export_data("csv"),
        )
        self.btn_export_csv.pack(pady=(0, 4))

        self.btn_export_excel = ctk.CTkButton(
            export_box,
            text="📊 Excel Olarak Dışa Aktar",
            width=180,
            height=26,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            command=lambda: self.export_data("xlsx"),
        )
        self.btn_export_excel.pack()

        self.btn_go_train = ctk.CTkButton(
            bottom_bar,
            text="Eğitim Aşamasına Geç →",
            width=240,
            height=42,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self.go_to_training,
        )
        self.btn_go_train.pack(side="right", padx=20, pady=18)

    def _setup_dark_treeview(self, parent):
        """ttk.Treeview bileşenini koyu temaya giydirir (veri load_data ile gelir)."""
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

    def load_data(self, file_name, df):
        """Yeni dosya seçildiğinde eski tabloyu temizler, gerçek ilk 50 satırı ve sütunları yükler."""
        self.current_file_name = file_name
        self.lbl_file.configure(text=f"Veri Ön İşleme | Dosya: {file_name}")

        # 1. Önceki dosyadan kalan satırları temizle
        self.tree.delete(*self.tree.get_children())

        # 2. Yeni sütun başlıklarını tanımla
        columns = [str(col) for col in df.columns]
        self.tree["columns"] = columns
        for col in columns:
            self.tree.heading(col, text=col)
            # stretch=False yapıyoruz ki çok sütunlu dosyalarda yatay kaydırma düzgün çalışsın
            self.tree.column(col, width=130, minwidth=90, anchor="center", stretch=False)

        # 3. İlk 50 satırı tabloya bas (NaN hücreler ekranda net görünsün)
        preview_df = df.head(50).fillna("NaN")
        for row in preview_df.itertuples(index=False, name=None):
            self.tree.insert("", "end", values=row)

        # 4. Sol alttaki Target Column menüsünü gerçek sütunlarla güncelle
        if columns:
            self.combo_target.configure(values=columns)
            self.combo_target.set(columns[-1])

    def open_nan_modal(self):
        if self.controller.working_df is None:
            messagebox.showwarning("Uyarı", "Önce bir veri dosyası yüklemelisiniz.")
            return
        NaNModal(self.controller, self.controller.working_df, on_update=self.on_data_updated)

    def open_encoding_modal(self):
     if self.controller.working_df is None:
        messagebox.showwarning("Uyarı", "Önce bir veri dosyası yüklemelisiniz.")
        return
     EncodingModal(self.controller, self.controller.working_df, on_update=self.on_data_updated)

    def on_data_updated(self, new_df):
        """Modal pencerede veri değiştikçe ana veriyi ve 50 satırlık tabloyu yeniler."""
        self.controller.working_df = new_df
        self.load_data(self.current_file_name, new_df)

    def reset_data(self):
        """Tüm NaN ve Encoding/Mapping işlemlerini geri alıp tabloyu orijinal haline döndürür."""
        if self.controller.original_df is None:
            return

        if self.controller.working_df.equals(self.controller.original_df):
            messagebox.showinfo(
                "Bilgi",
                "Veri zaten orijinal halinde; sıfırlanacak bir değişiklik bulunmuyor.",
            )
            return

        onay = messagebox.askyesno(
            "Veriyi Sıfırla",
            "Yapılan tüm NaN temizleme ve Encoding/Mapping işlemleri geri alınacak.\n"
            "Tabloyu ilk yüklenen orijinal haline döndürmek istiyor musunuz?",
        )
        if not onay:
            return

        self.controller.working_df = self.controller.original_df.copy()
        self.load_data(self.current_file_name, self.controller.working_df)
        self.controller.frames["train"].clear_trained_model()

    def go_to_training(self):
        selected_target = self.combo_target.get()
        self.controller.frames["train"].update_target_info(selected_target)
        self.controller.show_frame("train")

    def export_data(self, file_format):
        """Düzenlenen working_df tablosunu kullanıcının seçtiği konuma CSV veya Excel olarak kaydeder."""
        if self.controller.working_df is None:
            messagebox.showwarning("Uyarı", "Dışa aktarılacak bir veri bulunamadı.")
            return

        # Varsayılan dosya adı önerisi (ör: titanic_cleaned.csv)
        base_name = "processed_data"
        if getattr(self, "current_file_name", None):
            base_name = f"{os.path.splitext(self.current_file_name)[0]}_cleaned"

        if file_format == "csv":
            dialog_title = "CSV Olarak Kaydet"
            default_ext = ".csv"
            file_types = (("CSV Dosyası", "*.csv"), ("Tüm Dosyalar", "*.*"))
        else:
            dialog_title = "Excel Olarak Kaydet"
            default_ext = ".xlsx"
            file_types = (("Excel Dosyası", "*.xlsx"), ("Tüm Dosyalar", "*.*"))

        save_path = filedialog.asksaveasfilename(
            title=dialog_title,
            initialfile=f"{base_name}{default_ext}",
            defaultextension=default_ext,
            filetypes=file_types,
        )
        if not save_path:
            return  # Kullanıcı iptal tuşuna bastı

        # Linux dosya yöneticilerinde kullanıcı uzantı yazmazsa otomatik ekle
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
                "Dışa Aktarma Başarılı",
                f"Düzenlenen veri seti başarıyla kaydedildi:\n{save_path}",
            )
        except Exception as e:
            messagebox.showerror(
                "Kaydetme Hatası",
                f"Dosya kaydedilirken bir hata oluştu:\n{e}",
            )


# =============================================================================
# SAHNE 3: MODEL EĞİTİMİ VE DIŞA AKTARMA EKRANI
# =============================================================================
class TrainingFrame(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller

        # Aktif hedef sütun ve eğitilen son modeli hafızada tutuyoruz
        self.target_column = None
        self.active_pipeline = None
        self.active_model_name = None
        self.active_features = None
        self.active_task_type = None

        # --- ÜST BAR (Geri Dön Butonu + Aktif Target Bilgisi) ---
        top_bar = ctk.CTkFrame(self, height=50, fg_color="transparent")
        top_bar.pack(fill="x", padx=20, pady=(14, 10))

        btn_back = ctk.CTkButton(
            top_bar,
            text="← Geri Dön",
            width=110,
            height=34,
            fg_color="#374151",
            hover_color="#4B5563",
            command=lambda: self.controller.show_frame("preprocess"),
        )
        btn_back.pack(side="left")

        self.lbl_target_info = ctk.CTkLabel(
            top_bar,
            text="Model Eğitimi | Hedef Sütun: -",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.lbl_target_info.pack(side="left", padx=20)

        # --- MODEL BUTONLARI PANELİ ---
        models_frame = ctk.CTkFrame(self, corner_radius=12)
        models_frame.pack(fill="both", expand=True, padx=24, pady=(6, 16))
        models_frame.grid_columnconfigure((0, 1, 2), weight=1)

        # Classification (Mavi - 7 Model)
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

        # Regression (Turuncu - 6 Model)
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

        # --- ALT BAR: MODEL DIŞA AKTARMA (.pkl) ---
        export_bar = ctk.CTkFrame(self, fg_color="transparent")
        export_bar.pack(fill="x", padx=24, pady=(0, 20))

        self.btn_export = ctk.CTkButton(
            export_bar,
            text="💾 Eğitilen Modeli Dışa Aktar (.pkl)",
            height=46,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#059669",
            hover_color="#047857",
            state="disabled",
            command=self.export_model,
        )
        self.btn_export.pack(fill="x")

    def update_target_info(self, target_name):
        """2. sahneden geçerken seçili hedefi kaydeder ve eski eğitim durumunu sıfırlar."""
        self.target_column = target_name
        self.lbl_target_info.configure(text=f"Model Eğitimi | Hedef Sütun: {target_name}")
        self.active_pipeline = None
        self.active_model_name = None
        self.btn_export.configure(state="disabled")

    def clear_trained_model(self):
        """Eğitilmiş model hafızasını temizler ve dışa aktarma butonunu kilitler."""
        self.active_pipeline = None
        self.active_model_name = None
        self.active_features = None
        self.active_task_type = None
        self.btn_export.configure(state="disabled")

    def update_target_info(self, target_name):
        """2. sahneden geçerken seçili hedefi kaydeder ve eski eğitim durumunu sıfırlar."""
        self.target_column = target_name
        self.lbl_target_info.configure(text=f"Model Eğitimi | Hedef Sütun: {target_name}")
        self.clear_trained_model()

    def run_model(self, train_func, model_name, task_type):
        working_df = self.controller.working_df
        if working_df is None or not self.target_column:
            messagebox.showerror("Missing Information", "Lütfen önce veri dosyası ve hedef sütun seçin!")
            return

        # Şimdilik V1.2'deki data_processor'ı kullanıyoruz; 2. sahne bitince burası RAM'deki veriden çekecek
        basarili_mi, sonuc = prepare_dataframe(working_df, self.target_column)
        if not basarili_mi:
            messagebox.showerror("Data Error", sonuc)
            return

        X, y = sonuc

        try:
            metrikler, pipeline = train_func(X, y, model_name)
            self.active_pipeline = pipeline
            self.active_model_name = model_name
            self.active_features = X.columns.tolist()
            self.active_task_type = task_type
            self.btn_export.configure(state="normal")

            if task_type.lower() == "classification":
                f1, auc, cm = metrikler["F1"], metrikler["AUC"], metrikler["CM"]
                skor = f1
                mesaj = f"F1 Score: {f1:.4f}\nAUC: {auc}\n\nConfusion Matrix:\n{cm}"
            else:
                r2, mae, mse = metrikler["R2"], metrikler["MAE"], metrikler["MSE"]
                skor = r2
                mesaj = f"R2 Score: {r2:.4f}\nMAE: {mae:.4f}\nMSE: {mse:.4f}"

            if skor >= 0.80:
                messagebox.showinfo("Model Success!", f"Great! {model_name} trained successfully.\n\n{mesaj}")
            else:
                messagebox.showwarning("Low Score", f"{model_name} trained but score is low.\n\n{mesaj}")

        except Exception as e:
            messagebox.showerror("Engine Error", f"Error:\n{str(e)}")

    def export_model(self):
        """Eğitilmiş pipeline'ı meta verileriyle birlikte .pkl dosyası olarak diske kaydeder."""
        if self.active_pipeline is None:
            messagebox.showwarning("Uyarı", "Dışa aktarılacak eğitilmiş bir model bulunamadı.")
            return

        # Model adından temiz dosya adı üret (Örn: random_forest_classifier_model.pkl)
        safe_name = self.active_model_name.lower().replace(" ", "_")
        default_filename = f"{safe_name}_model.pkl"

        save_path = filedialog.asksaveasfilename(
            title="Eğitilen Modeli Kaydet (.pkl)",
            initialfile=default_filename,
            defaultextension=".pkl",
            filetypes=(("Pickle / Joblib Model", "*.pkl"), ("Tüm Dosyalar", "*.*")),
        )
        if not save_path:
            return  # Kullanıcı iptal etti

        # Linux dosya yöneticisinde kullanıcı uzantı yazmazsa otomatik tamamla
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
                "Model Dışa Aktarıldı",
                f"'{self.active_model_name}' başarıyla paketlenip kaydedildi:\n{save_path}\n\n"
                f"Paket İçeriği: Model Pipeline + {len(self.active_features)} Özellik Sütunu",
            )
        except Exception as e:
            messagebox.showerror(
                "Dışa Aktarma Hatası",
                f"Model kaydedilirken bir hata oluştu:\n{e}",
            )


if __name__ == "__main__":
    app = AutoMLAppV2()
    app.mainloop()