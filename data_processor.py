import pandas as pd


def prepare_dataframe(df, target_column):
    """
    Validates the in-memory working_df from Stage 2 and splits it into
    model-ready (X, y) pairs.
    """
    if df is None or df.empty:
        return False, "The dataset is empty or has not been loaded yet."

    work_df = df.copy()
    target = str(target_column).strip()
    work_df.columns = work_df.columns.astype(str).str.strip()

    # 1. Verify target column exists
    if target not in work_df.columns:
        return False, f"Target column '{target}' was not found in the dataset."

    # 2. Check for missing values (NaN) in the target column
    target_nans = int(work_df[target].isna().sum())
    if target_nans > 0:
        return False, (
            f"Target column '{target}' contains {target_nans} missing (NaN) values.\n"
            "Please return to Preprocessing and clean missing values via NaN Settings."
        )

    y = work_df[target]
    X = work_df.drop(columns=[target])

    # 3. Ensure target column is numeric (required for XGBoost/LightGBM and metrics)
    if pd.api.types.is_bool_dtype(y):
        y = y.astype(int)
    elif not pd.api.types.is_numeric_dtype(y):
        return False, (
            f"Target column '{target}' is still text/categorical.\n"
            "Please convert it to numeric in Mapping & Encoding "
            "(using Label Encoding or Manual Mapping)."
        )

    # 4. Check for remaining NaN values in features (X)
    total_x_nans = int(X.isna().sum().sum())
    if total_x_nans > 0:
        nan_cols = X.columns[X.isna().any()].tolist()
        return False, (
            f"Feature columns still contain {total_x_nans} missing (NaN) values.\n"
            f"Affected columns: {', '.join(nan_cols[:5])}\n\n"
            "Please return to Preprocessing and clean them via NaN Settings."
        )

    # 5. Check for unencoded text/categorical columns in features (X)
    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    if cat_cols:
        return False, (
            "The following categorical/text columns must be encoded or dropped before training:\n"
            f"{', '.join(cat_cols[:6])}\n\n"
            "Please return to Preprocessing and handle them in Mapping & Encoding."
        )

    # 6. Convert any boolean columns to 0/1 integers
    bool_cols = X.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        X[bool_cols] = X[bool_cols].astype(int)

    X = X.select_dtypes(include=["number"])
    if X.empty:
        return False, "No numeric feature columns are available for training."

    return True, (X, y)

def prepare_unsupervised_dataframe(df):
    """
    Validates the in-memory working_df from Stage 2 for unsupervised learning
    (no target column) and returns a model-ready feature DataFrame (X).
    """
    if df is None or df.empty:
        return False, "The dataset is empty or has not been loaded yet."

    X = df.copy()
    X.columns = X.columns.astype(str).str.strip()

    # 1. Check for remaining NaN values across the entire dataset
    total_nans = int(X.isna().sum().sum())
    if total_nans > 0:
        nan_cols = X.columns[X.isna().any()].tolist()
        return False, (
            f"Dataset still contains {total_nans} missing (NaN) values.\n"
            f"Affected columns: {', '.join(nan_cols[:5])}\n\n"
            "Please return to Preprocessing and clean them via NaN Settings."
        )

    # 2. Check for unencoded text/categorical columns
    cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    if cat_cols:
        return False, (
            "The following categorical/text columns must be encoded or dropped before training:\n"
            f"{', '.join(cat_cols[:6])}\n\n"
            "Please return to Preprocessing and handle them in Mapping & Encoding."
        )

    # 3. Convert any boolean columns to 0/1 integers
    bool_cols = X.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        X[bool_cols] = X[bool_cols].astype(int)

    # 4. Keep only numeric columns and ensure data is not empty
    X = X.select_dtypes(include=["number"])
    if X.empty:
        return False, "No numeric feature columns are available for training."

    return True, X