# AutoML Studio Pro 🚀

AutoML Studio Pro is a professional desktop application built with Python and `CustomTkinter` that allows users to train Machine Learning models without writing a single line of code. With its user-friendly interface, you can seamlessly load datasets, select target columns, and instantly view model performances with advanced analysis metrics.

## 🌟 Advanced Features
- **Modular & DRY Architecture:** Cleanly separated into GUI (`main_gui.py`), Data Processing (`data_processor.py`), and ML Engines (`models_classification.py`, `models_regression.py`), powered by unified Scikit-learn `Pipeline` workflows.
- **13 Core Algorithms:** Performs Classification (Logistic Regression, SVC, Gaussian Naive Bayes, KNN Classifier, Random Forest Classifier, XGBoost Classifier, LightGBM Classifier) and Regression (Linear Regression, SVR, KNN Regression, Random Forest Regression, XGBoost Regression, LightGBM Regression) tasks with a single click.
- **Auto-Scaling & Target Safeguards:** Encapsulates `StandardScaler` inside model pipelines to prevent mathematical crashes in distance-based models (SVC/SVR/KNN), applies `LabelEncoder` on classification targets for seamless XGBoost compatibility, and validates numeric targets for regression tasks.
- **Comprehensive Model Analysis:** Evaluates models using a true data scientist approach rather than a single score, providing detailed reports:
  - **For Classification:** `Weighted F1-Score` for imbalanced datasets, `AUC (Area Under the Curve)` for probability separation success, and `Confusion Matrix` for prediction details.
  - **For Regression:** `R2-Score` for the model's data explanation variance, along with `MAE (Mean Absolute Error)` and `MSE (Mean Squared Error)` to observe the average deviation.
- **Smart Data Filtering:** Automatically detects and drops empty cells (`NaN`) to ensure system stability.

## 📖 How to Use
Using the application is extremely simple:
1. **Load Data:** Click the *"📂 Select Data File (.csv / .xlsx)"* button on the interface and choose the dataset on your computer. The system will read the file and detect column headers in milliseconds.
2. **Set Target:** Select the **Target Column** you want to predict from the dropdown menu.
3. **Ignite the Model:** Click one of the 13 buttons at the bottom depending on your dataset type:
   * If your target is a category (e.g., Sick/Healthy, Spam/Not Spam), use the **Blue (Classification)** buttons.
   * If your target is a numerical value (e.g., House Price, Temperature), use the **Orange (Regression)** buttons.
4. **Review Results:** The model will be trained in seconds, and a stylish popup report containing advanced metrics like AUC, MAE, R2, and Confusion Matrix will appear on your screen.

## 🛠️ Data Requirements (Version V1.2)
This version enforces strict data acceptance rules to keep the mathematical error margin at zero. To get the best results, your dataset must comply with the following:
1. **Format:** Only `.csv`, `.xls`, and `.xlsx` file extensions are supported.
2. **Numeric Features (`X`):** Feature columns must **not** contain text (string) based categorical variables such as `"Yes/No"` or `"Male/Female"`. Users must encode text features into numbers before loading the dataset; non-numeric feature columns are automatically ignored to prevent crashes. For regression tasks, the target column (`y`) must also be numeric.
3. **Clean Headers:** Column names should not rely on trailing or leading spaces (though the processor automatically strips whitespace).

## 🚀 Installation and Execution
1. After downloading the project to your local machine, install the required libraries:
```bash
pip install pandas scikit-learn customtkinter openpyxl xgboost lightgbm
```

2. Run the main interface file:
```bash
python main_gui.py
```