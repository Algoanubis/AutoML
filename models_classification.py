import warnings
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix

warnings.filterwarnings('ignore')


def train_classification_model(X, y, model_name):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVC": SVC(kernel='rbf', probability=True),
        "Gaussian NB": GaussianNB(),
        "KNN Classifier": KNeighborsClassifier(n_neighbors=5),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost Classifier": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss'),
        "LightGBM Classifier": LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1),
    }

    if model_name not in models:
        raise ValueError(f"Unknown classification model: {model_name}")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    _, counts = np.unique(y_encoded, return_counts=True)
    stratify_param = y_encoded if counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=stratify_param)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", models[model_name])
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)

    try:
        y_prob = pipeline.predict_proba(X_test)
        if len(pipeline.classes_) == 2:
            auc = roc_auc_score(y_test, y_prob[:, 1])
        else:
            auc = roc_auc_score(y_test, y_prob, multi_class='ovr')
        auc = round(auc, 4)
    except Exception:
        auc = "N/A"

    metrikler = {"F1": f1, "AUC": auc, "CM": cm}
    return metrikler, pipeline