# AutoML Studio Pro 🚀

A desktop Machine Learning application built with **Python**, **CustomTkinter**, and **Scikit-learn**. You can load CSV or Excel datasets, clean missing values, convert text columns into numbers, train 13 different ML models, and export your trained model as a `.pkl` file without writing code.

---

## ✨ What's New in v2.0

In v2.0, the app moved from a single screen (`v1.2`) to a **3-stage workflow**. It keeps a safe backup of your original file in memory, so you can undo your changes anytime with one click.

1. **Stage 1 — Upload Dataset (`UploadFrame`)**
   * Load `.csv`, `.xlsx`, and `.xls` files easily.
   * Includes a **Reset** button in the next stage to restore your original dataset at any time.

2. **Stage 2 — Data Preprocessing & Live Preview (`PreprocessFrame`)**
   * **Live Table Preview:** View the first 50 rows of your dataset in a dark-themed table that updates immediately after every change.
   * **Missing Values (NaN) Window:** See how many missing values each column has. You can delete rows with missing values or fill empty cells with the column average, custom text, or a number.
   * **Mapping & Encoding Window:** Convert text/categorical columns into numbers with helpful tips:
     * **Label Encoding (0/1):** For columns with 2 unique values (like Male/Female).
     * **One-Hot Encoding:** For columns with 3 to 20 categories (with an optional `drop_first` checkbox).
     * **Manual Mapping:** Assign your own numbers to each category (e.g., `Low -> 0`, `Medium -> 1`, `High -> 2`).
     * **Drop Column:** Remove IDs, names, or columns you don't need.
   * **Export Clean Data:** Save your cleaned dataset as a new `.csv` or `.xlsx` file.

3. **Stage 3 — Model Training & `.pkl` Export (`TrainingFrame`)**
   * **Safety Check Before Training:** Checks your dataset before starting so the app won't crash if there are forgotten NaN values or text columns.
   * **13 Built-in Models:** Every model runs inside a clean Scikit-learn `Pipeline` with `StandardScaler`, including **XGBoost** and **LightGBM**.
   * **Export Trained Model (`.pkl`):** Saves your trained model together with the target column name and the exact list of feature columns using `joblib`.

---

## 🧠 Supported Models

| Classification (7 Models) | Regression (6 Models) |
| :--- | :--- |
| Logistic Regression | Linear Regression |
| Support Vector Classifier (SVC) | Support Vector Regressor (SVR) |
| Gaussian Naive Bayes | KNN Regression |
| KNN Classifier | Random Forest Regression |
| Random Forest Classifier | XGBoost Regression |
| XGBoost Classifier | LightGBM Regression |
| LightGBM Classifier | — |

---

## 📂 Project Structure

```text
AutoML/
├── main.py                  # Main window and 3-stage CustomTkinter interface
├── data_processor.py        # Checks dataset health and splits features (X) and target (y)
├── nan_modal.py             # Window for viewing and fixing missing (NaN) values
├── encoding_modal.py        # Window for converting text columns into numbers
├── models_classification.py # 7 classification models and score metrics (F1, AUC, CM)
├── models_regression.py     # 6 regression models and score metrics (R², MAE, MSE)
├── requirements.txt         # Required Python libraries
└── LICENSE                  # MIT License
```

---

## 🛠️ Installation & How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Algoanubis/AutoML.git](https://github.com/Algoanubis/AutoML.git)
   cd AutoML
   ```

2. **Install required libraries:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python main.py
   ```

### How to Use an Exported `.pkl` Model

```python
import joblib
import pandas as pd

# Load the saved model bundle
bundle = joblib.load("random_forest_classifier_model.pkl")
model = bundle["model"]
features = bundle["features"]

# Create a DataFrame with the exact same column order used during training
new_data = pd.DataFrame([[...]], columns=features)
prediction = model.predict(new_data)[0]
print("Prediction:", prediction)
```

---

## 🗺️ Roadmap (v3.0)

* **Data Visualization Stage:** Add charts like histograms, correlation heatmaps, boxplots, and scatter plots.
* **Unsupervised Learning Stage:** Add clustering tools such as K-Means (with Elbow method), Hierarchical Clustering, and DBSCAN.
* **AI Helper Bot (RAG):** Add an optional Gemini assistant (using your own API key) that answers questions using the AutoML user guide.

---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.