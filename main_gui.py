import customtkinter as ctk
from tkinter import filedialog, messagebox
import os
from data_processor import load_and_prepare_data, get_column_names
from models_classification import train_classification_model
from models_regression import train_regression_model

class AutoMLApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Main Window Settings
        self.title("AutoML Studio Pro")
        self.geometry("1200x800")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # --- 1. TARGET COLUMN SELECTION (Dropdown) ---
        self.label_hedef = ctk.CTkLabel(self, text="Select Target Column:", font=("Arial", 22, "bold"))
        self.label_hedef.pack(pady=(60, 15))
        
        # Using OptionMenu instead of Entry
        self.combo_hedef = ctk.CTkOptionMenu(self, width=450, height=50, font=("Arial", 16), 
                                             values=["Please select a file first..."])
        self.combo_hedef.pack(pady=10)
        
        # --- 2. FILE SELECTION BUTTON ---
        self.btn_dosya_sec = ctk.CTkButton(self, text="📂 Select Data File (.csv / .xlsx)", 
                                           font=("Arial", 18, "bold"), width=350, height=60,
                                           fg_color="#27ae60", hover_color="#2ecc71", 
                                           command=self.dosya_sec)
        self.btn_dosya_sec.pack(pady=30)
        
        self.label_dosya_yolu = ctk.CTkLabel(self, text="Selected File: None", text_color="gray", font=("Arial", 14))
        self.label_dosya_yolu.pack(pady=10)
        
        # --- 3. MODELS (Grid Layout) ---
        self.frame_modeller = ctk.CTkFrame(self)
        self.frame_modeller.pack(pady=20, padx=40, fill="both", expand=True)
        
        self.frame_modeller.grid_columnconfigure(0, weight=1)
        self.frame_modeller.grid_columnconfigure(1, weight=1)
        self.frame_modeller.grid_columnconfigure(2, weight=1)
        
        # --- CLASSIFICATION MODELS (Blue - 7 Models) ---
        lbl_class = ctk.CTkLabel(self.frame_modeller, text="Classification Models", font=("Arial", 16, "bold"))
        lbl_class.grid(row=0, column=0, columnspan=3, pady=(10, 5))

        self.btn_logistic = ctk.CTkButton(self.frame_modeller, text="Logistic Regression", font=("Arial", 15, "bold"), height=42, 
                                          command=lambda: self.run_model(train_classification_model,"Logistic Regression","Classification"))
        self.btn_logistic.grid(row=1, column=0, padx=10, pady=7, sticky="ew")
        
        self.btn_svc = ctk.CTkButton(self.frame_modeller, text="SVC", font=("Arial", 15, "bold"), height=42, 
                                     command=lambda: self.run_model(train_classification_model,"SVC","Classification"))
        self.btn_svc.grid(row=1, column=1, padx=10, pady=7, sticky="ew")
        
        self.btn_gnb = ctk.CTkButton(self.frame_modeller, text="Gaussian NB", font=("Arial", 15, "bold"), height=42, 
                                     command=lambda: self.run_model(train_classification_model, "Gaussian NB","Classification"))
        self.btn_gnb.grid(row=1, column=2, padx=10, pady=7, sticky="ew")

        self.btn_knn_cls = ctk.CTkButton(self.frame_modeller, text="KNN Classifier", font=("Arial", 15, "bold"), height=42, 
                                         command=lambda: self.run_model(train_classification_model, "KNN Classifier","Classification"))
        self.btn_knn_cls.grid(row=2, column=0, padx=10, pady=7, sticky="ew")

        self.btn_rf_cls = ctk.CTkButton(self.frame_modeller, text="Random Forest Classifier", font=("Arial", 15, "bold"), height=42, 
                                        command=lambda: self.run_model(train_classification_model, "Random Forest Classifier","Classification"))
        self.btn_rf_cls.grid(row=2, column=1, padx=10, pady=7, sticky="ew")

        self.btn_xgb_cls = ctk.CTkButton(self.frame_modeller, text="XGBoost Classifier", font=("Arial", 15, "bold"), height=42, 
                                         command=lambda: self.run_model(train_classification_model, "XGBoost Classifier","Classification"))
        self.btn_xgb_cls.grid(row=2, column=2, padx=10, pady=7, sticky="ew")

        self.btn_lgbm_cls = ctk.CTkButton(self.frame_modeller, text="LightGBM Classifier", font=("Arial", 15, "bold"), height=42, 
                                          command=lambda: self.run_model(train_classification_model, "LightGBM Classifier","Classification"))
        self.btn_lgbm_cls.grid(row=3, column=0, columnspan=3, padx=10, pady=7, sticky="ew")

        # --- REGRESSION MODELS (Orange - 6 Models) ---
        lbl_reg = ctk.CTkLabel(self.frame_modeller, text="Regression Models", font=("Arial", 16, "bold"))
        lbl_reg.grid(row=4, column=0, columnspan=3, pady=(18, 5))

        self.btn_linear = ctk.CTkButton(self.frame_modeller, text="Linear Regression", font=("Arial", 15, "bold"), height=42, fg_color="#d35400", hover_color="#e67e22", 
                                        command=lambda: self.run_model(train_regression_model, "Linear Regression", "Regression"))
        self.btn_linear.grid(row=5, column=0, padx=10, pady=7, sticky="ew")
        
        self.btn_svr = ctk.CTkButton(self.frame_modeller, text="SVR", font=("Arial", 15, "bold"), height=42, fg_color="#d35400", hover_color="#e67e22", 
                                     command=lambda: self.run_model(train_regression_model, "SVR", "Regression"))
        self.btn_svr.grid(row=5, column=1, padx=10, pady=7, sticky="ew")

        self.btn_knn_reg = ctk.CTkButton(self.frame_modeller, text="KNN Regression", font=("Arial", 15, "bold"), height=42, fg_color="#d35400", hover_color="#e67e22", 
                                         command=lambda: self.run_model(train_regression_model, "KNN Regression", "Regression"))
        self.btn_knn_reg.grid(row=5, column=2, padx=10, pady=7, sticky="ew")

        self.btn_rf_reg = ctk.CTkButton(self.frame_modeller, text="Random Forest Regression", font=("Arial", 15, "bold"), height=42, fg_color="#d35400", hover_color="#e67e22", 
                                        command=lambda: self.run_model(train_regression_model, "Random Forest Regression", "Regression"))
        self.btn_rf_reg.grid(row=6, column=0, padx=10, pady=7, sticky="ew")

        self.btn_xgb_reg = ctk.CTkButton(self.frame_modeller, text="XGBoost Regression", font=("Arial", 15, "bold"), height=42, fg_color="#d35400", hover_color="#e67e22", 
                                         command=lambda: self.run_model(train_regression_model, "XGBoost Regression", "Regression"))
        self.btn_xgb_reg.grid(row=6, column=1, padx=10, pady=7, sticky="ew")

        self.btn_lgbm_reg = ctk.CTkButton(self.frame_modeller, text="LightGBM Regression", font=("Arial", 15, "bold"), height=42, fg_color="#d35400", hover_color="#e67e22", 
                                          command=lambda: self.run_model(train_regression_model, "LightGBM Regression", "Regression"))
        self.btn_lgbm_reg.grid(row=6, column=2, padx=10, pady=7, sticky="ew")
        
        self.secilen_dosya_yolu = None
        
    def dosya_sec(self):
        # Opens the standard OS file dialog
        dosya = filedialog.askopenfilename(
            title="Select Data File for Model",
            filetypes=(("Data Files", "*.csv *.xlsx *.xls"), ("All Files", "*.*"))
        )
        
        if dosya:
            self.secilen_dosya_yolu = dosya
            # Showing only the filename to the user, not the full path
            dosya_adi = os.path.basename(dosya)
            self.label_dosya_yolu.configure(text=f"Selected File: {dosya_adi}", text_color="white")

            basarili, kolonlar = get_column_names(dosya)
            if basarili and kolonlar:
                self.combo_hedef.configure(values=kolonlar) # Load columns into the menu
                self.combo_hedef.set(kolonlar[-1]) # The target column is usually at the end, select it automatically
            else:
                messagebox.showerror("Read Error", "Could not read the columns of the file! Please check the format.")
                self.combo_hedef.configure(values=["Error Occurred"])
                self.combo_hedef.set("Error Occurred")


    def run_model(self, train_func, model_name, task_type):
        if not self.secilen_dosya_yolu:
            messagebox.showerror("Missing Information", "Please select a data file (.csv/.xlsx) first!")
            return
        hedef_sutun = self.combo_hedef.get()
        if hedef_sutun == "Please select a file first..." or hedef_sutun == "Error Occurred":
            messagebox.showerror("Missing Information", "Please select a valid target column!")
            return
        basarili_mi, sonuc = load_and_prepare_data(self.secilen_dosya_yolu, hedef_sutun)
        if not basarili_mi:
            messagebox.showerror("Data Error", sonuc)
            return
        X, y = sonuc

        try:
            metrikler, pipline = train_func(X, y, model_name)
            self.aktif_model = pipline
            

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

if __name__ == "__main__":
    app = AutoMLApp()
    app.mainloop()