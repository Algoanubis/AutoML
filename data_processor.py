import pandas as pd
import os

def load_and_prepare_data(file_path, target_column):

    """
    Reads the CSV or Excel file chosen by the user, splits the target column, and returns X and y ready for modeling.
    """
    # 1. Fetches the file extension (.csv or .xlsx) 
    _, file_extension = os.path.splitext(file_path)
    
    try:
        # 2. Read the file with pandas according to its formats
        if file_extension.lower() == '.csv':
            df = pd.read_csv(file_path)
        elif file_extension.lower() in ['.xls', '.xlsx']:
            df = pd.read_excel(file_path)
        else:
            # If it is neither CSV nor Excel, send 'False' and an error message
            return False, "Error: Only files with .csv or .xlsx extensions are supported!"
        target = str(target_column).strip()
        df.columns = df.columns.astype(str).str.strip()
        # 3. Does the target column entered by the user in the interface actually exist in the table?
        if target not in df.columns:
            return False, f"Error: 'A column named {target}' was not found!"
        
        df = df.dropna()

        y = df[target]
        X_numeric = df.drop(columns= [target])

        X = X_numeric.select_dtypes(include=['int64', 'float64', 'int32', 'float32'])

        if X.empty:
            return False, "Error: Feature columns must be numeric!"
            
        return True, (X, y)
        
    except Exception as e:
        return False, f"An error occurred while reading the file: {str(e)}"



def get_column_names(file_path):
    """
    Reads only the headers (column names) of the file.
    Since it doesn't load the entire data, it runs instantly.
    """
    _, file_extension = os.path.splitext(file_path)
    try:
        if file_extension.lower() == '.csv':
            # Reads only the 0th row (headers), works at light speed even on massive files
            df = pd.read_csv(file_path, nrows=0) 
        elif file_extension.lower() in ['.xls', '.xlsx']:
            df = pd.read_excel(file_path, nrows=0)
        else:
            return False, []
            
        return True, list(df.columns)
    except Exception:
        return False, []

def prepare_dataframe(df, target_column):
    """
    2. sahneden gelen RAM'deki güncel working_df tablosunu doğrular
    ve model eğitimi için (X, y) olarak ayırır.
    """
    if df is None or df.empty:
        return False, "Veri seti boş veya henüz yüklenmedi!"

    work_df = df.copy()
    target = str(target_column).strip()
    work_df.columns = work_df.columns.astype(str).str.strip()

    # 1. Hedef sütun tabloda var mı?
    if target not in work_df.columns:
        return False, f"'{target}' adında bir hedef sütun bulunamadı!"

    # 2. Hedef sütunda eksik veri (NaN) kalmış mı?
    target_nans = int(work_df[target].isna().sum())
    if target_nans > 0:
        return False, (
            f"Hedef sütun '{target}' içinde {target_nans} adet NaN değer bulunuyor.\n"
            "Lütfen 2. sahnedeki NaN Ayarları'ndan eksik verileri temizleyin."
        )

    y = work_df[target]
    X = work_df.drop(columns=[target])

    # 3. Hedef sütun metin/kategorik kalmış mı? (XGBoost/LightGBM ve metrik güvenliği)
    if pd.api.types.is_bool_dtype(y):
        y = y.astype(int)
    elif not pd.api.types.is_numeric_dtype(y):
        return False, (
            f"Hedef sütun '{target}' hâlâ metin/kategorik tipinde.\n"
            "Lütfen 2. sahnedeki Mapping & Encoding menüsünden hedef sütunu "
            "sayısala çevirin (Label Encoding veya Manuel Mapping)."
        )

    # 4. Özelliklerde (X) unutulmuş NaN değeri var mı?
    total_x_nans = int(X.isna().sum().sum())
    if total_x_nans > 0:
        nan_cols = X.columns[X.isna().any()].tolist()
        return False, (
            f"Özellik sütunlarında toplam {total_x_nans} adet eksik veri (NaN) kalmış.\n"
            f"Eksik veri içeren sütunlar: {', '.join(nan_cols[:5])}\n\n"
            "Lütfen 2. sahneye dönüp NaN Ayarları'ndan temizleyin."
        )

    # 5. Özelliklerde (X) encode edilmemiş metin/kategorik sütun kalmış mı?
    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    if cat_cols:
        return False, (
            "Model eğitimine geçmeden önce sayısala çevrilmesi veya silinmesi gereken metin sütunları var:\n"
            f"{', '.join(cat_cols[:6])}\n\n"
            "Lütfen 2. sahneye dönüp Mapping & Encoding menüsünden bu sütunları düzenleyin."
        )

    # 6. Olası bool sütunlarını 0/1 tam sayısına çevir
    bool_cols = X.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        X[bool_cols] = X[bool_cols].astype(int)

    X = X.select_dtypes(include=["number"])
    if X.empty:
        return False, "Eğitim için kullanılabilir sayısal özellik sütunu bulunamadı!"

    return True, (X, y)