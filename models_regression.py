import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings('ignore')


def train_regression_model(X, y, model_name):
    models = {
        "Linear Regression": LinearRegression(),
        "SVR": SVR(kernel='rbf'),
        "KNN Regression": KNeighborsRegressor(n_neighbors=5),
        "Random Forest Regression": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost Regression": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
        "LightGBM Regression": LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1),
    }

    if model_name not in models:
        raise ValueError(f"Unknown regression model: {model_name}")

    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Target column must be numeric for Regression models! Please select a numeric column or use a Classification model.")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", models[model_name])
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    metrikler = {"R2": r2, "MAE": mae, "MSE": mse}
    return metrikler, pipeline