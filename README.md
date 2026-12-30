# Employee Attrition Prediction Using Ensemble Techniques

## 1. Project Overview

This project builds a complete, beginner-friendly supervised binary classification system to predict employee attrition (`Attrition = Yes` vs. `Attrition = No`) using historical HR data. It compares four tree-based ensemble algorithms—with **Gradient Boosting (`GradientBoostingClassifier`)** as the primary model and **Random Forest**, **AdaBoost**, and **XGBoost** as benchmark models—using leak-free preprocessing , imbalance-aware training, cross-validated hyperparameter tuning, and balanced evaluation metrics.

> **Responsible AI Note:** Predictions are intended strictly as **decision-support signals** for proactive, supportive HR retention planning—never as definitive judgments about individual employees. Protected or sensitive attributes must not be used as a basis for discriminatory employment decisions.

---

## 2. Problem Statement

Employee turnover creates direct recruiting, onboarding, and training costs alongside indirect losses in institutional knowledge, productivity, and team morale. Formulated as a **binary classification** problem:

- **Target variable:** `Attrition`
  - `Yes` (1): Employee left the organization
  - `No` (0): Employee stayed with the organization

The goal is to identify employees at higher risk of leaving while balancing missed departures (**False Negatives**) against unnecessary check-ins (**False Positives**).

---

## 3. Objectives

1. Conduct thorough Exploratory Data Analysis (EDA) to uncover workforce patterns associated with attrition.
2. Build a leak-free preprocessing pipeline tailored to tree-based ensemble models.
3. Train and compare four ensemble classifiers on a consistent 80:20 stratified split (`random_state=42`).
4. Evaluate models using Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and classification reports—prioritizing **F1-score** and **Recall** for `Attrition = Yes` rather than Accuracy alone.
5. Tune the primary `GradientBoostingClassifier` using `RandomizedSearchCV` with 5-fold stratified cross-validation strictly on the training set.
6. Interpret the top predictive features (explicitly distinguishing correlation/importance from causation) and select the best model based on actual empirical performance.

---

## 4. Dataset Overview

- **Source file:** `HR_Employee_Attrition (1).csv` (kept untouched in its existing location)
- **Dimensions:** `1,470` rows × `35` columns (`26` numerical `int64`, `9` string `str`)
- **Missing values:** `0`
- **Duplicate rows:** `0`
- **Target distribution (`Attrition`):**
  - `No` (Stay): `1,233` employees (`83.88%`)
  - `Yes` (Leave): `237` employees (`16.12%`)
- **Dropped non-informative columns:** `EmployeeCount`, `Over18`, `StandardHours` (constant values across all rows), and `EmployeeNumber` (unique identifier)
- **Modeling features:** `30` features (`7` categorical + `23` numerical)

---

## 5. Technologies Used

- **Python** 3.14
- **NumPy** & **Pandas** — data manipulation and analysis
- **Matplotlib** & **Seaborn** — exploratory and evaluation visualizations
- **Scikit-learn** — pipelines, `ColumnTransformer`, `OneHotEncoder`, ensemble models, `RandomizedSearchCV`, metrics
- **XGBoost** — `XGBClassifier`
- **Jupyter Notebook** — interactive, reproducible workflow

---

## 6. Machine Learning Algorithms

| Role | Algorithm | Ensemble Family | Imbalance Handling |
| :--- | :--- | :--- | :--- |
| **Primary Model** | `GradientBoostingClassifier` | Gradient Boosting | Balanced `sample_weight` (`y_train` only) |
| Benchmark | `RandomForestClassifier` | Bagging | `class_weight="balanced"` |
| Benchmark | `AdaBoostClassifier` | Adaptive Boosting | Balanced `sample_weight` (`y_train` only) |
| Benchmark | `XGBClassifier` (XGBoost) | Gradient Boosting | `scale_pos_weight = 5.19` (`y_train` only) |

---

## 7. Project Workflow

1. **Project Introduction** — problem definition, business motivation, objectives.
2. **Import Libraries** — reproducible setup with `random_state=42`.
3. **Dataset Loading & Understanding** — shape, head/tail, dtypes, target distribution.
4. **Exploratory Data Analysis (EDA)** — quality checks, distributions, satisfaction/work-life balance, department/job-role attrition, correlations, heatmap.
5. **Data Preprocessing** — drop non-informative columns, IQR outlier audit (valid records retained), no scaling needed for trees, leak-free `OneHotEncoder` inside `ColumnTransformer`.
6. **Train-Test Split** — stratified 80:20 split (`1,176` train / `294` test).
7. **Model Development** — train all four ensemble models on identical splits with training/prediction timing.
8. **Model Evaluation** — Accuracy, Precision, Recall, F1-score, ROC-AUC, classification reports.
9. **Visualization & Interpretation** — comparison bar chart, 2×2 confusion matrices, ROC curves, Top 10 feature importance plot.
10. **Hyperparameter Tuning** — 5-fold stratified `RandomizedSearchCV` (`n_iter=20`, `scoring="f1"`) on `GradientBoostingClassifier` using training data only.
11. **Final Model Selection** — empirical selection with False Positive / False Negative discussion.
12. **Final Conclusion** — findings, implications, responsible AI note, limitations, future work.

---

## 8. Exploratory Data Analysis Highlights

- **Class imbalance:** Only `16.12%` of employees left (`237/1,470`), so accuracy alone would be misleading.
- **Age & Income:** Employees who left had a lower median age (`32.0` vs. `36.0` years) and lower median monthly income (`$3,202` vs. `$5,204`).
- **Workplace patterns:** Higher attrition rates appear among employees working overtime, traveling frequently, reporting low `JobSatisfaction` or poor `WorkLifeBalance`, and in roles such as Sales Representative and Laboratory Technician.
- **Top numerical correlations with `Attrition`:**
  - *Negative:* `TotalWorkingYears` (`-0.171`), `JobLevel` (`-0.169`), `YearsInCurrentRole` (`-0.161`), `MonthlyIncome` (`-0.160`), `Age` (`-0.159`).
  - *Positive:* `DistanceFromHome` (`+0.078`), `NumCompaniesWorked` (`+0.043`), `MonthlyRate` (`+0.015`).

---

## 9. Model Evaluation Methodology

Because employee attrition is imbalanced and business-sensitive, **missing a departing employee (False Negative)** is generally more costly than flagging a staying employee for a supportive check-in (False Positive). All models are evaluated on the untouched test set (`294` rows: `247` No, `47` Yes) and ranked primarily by **F1-Score (`Attrition = Yes`)** alongside **Recall (`Attrition = Yes`)** and **ROC-AUC**—never by Accuracy alone.

---

## 10. Actual Model Comparison Results

Results from executing `Employee_Attrition_Prediction.ipynb` end-to-end on the untouched test set (sorted by **F1-Score for `Attrition = Yes`**, descending):

| Rank | Model | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | Train Time (s) | Predict Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **AdaBoost** | 0.7619 | 0.3763 | **0.7447** | **0.5000** | **0.7978** | 0.5758 | 0.0745 |
| 2 | Gradient Boosting | 0.8095 | 0.4237 | 0.5319 | 0.4717 | 0.7851 | 0.6689 | 0.0220 |
| 3 | Random Forest | **0.8333** | **0.4773** | 0.4468 | 0.4615 | 0.7902 | 0.6506 | 0.2616 |
| 4 | Gradient Boosting (Tuned) | 0.7789 | 0.3750 | 0.5745 | 0.4538 | 0.7778 | 32.2997 | 0.0261 |
| 5 | XGBoost | 0.8197 | 0.4348 | 0.4255 | 0.4301 | 0.7724 | 1.0826 | 0.0494 |

**Hyperparameter Tuning (`GradientBoostingClassifier`):**
- Best 5-fold CV F1-score: **`0.5388`** (`32.30s`)
- Best parameters: `n_estimators=150`, `learning_rate=0.08`, `max_depth=2`, `min_samples_split=5`, `min_samples_leaf=4`, `subsample=0.85`
- Tuning raised test **Recall (Yes)** from `0.5319` to `0.5745`, though test F1-score (`0.4538`) and ROC-AUC (`0.7778`) were slightly lower than baseline on the 47-positive test split—illustrating small-sample variance.

---

## 11. Best-Performing Model

**Selected Best Model: `AdaBoost`**

Although `GradientBoostingClassifier` was designated as the primary model, empirical evaluation shows **`AdaBoost`** achieved the strongest overall performance on the attrition-focused criteria:
- **F1-Score (Yes):** `0.5000` (highest)
- **Recall (Yes):** `0.7447` (highest — correctly identified **35 of 47** departing employees)
- **ROC-AUC:** `0.7978` (highest)
- **Precision (Yes):** `0.3763` | **Accuracy:** `0.7619`

**Confusion Matrix Breakdown (`AdaBoost`, test set `n = 294`):**
- **True Negatives (TN):** `189`
- **False Positives (FP):** `58`
- **False Negatives (FN):** `12`
- **True Positives (TP):** `35`

While `Random Forest` achieved the highest Accuracy (`0.8333`) and Precision (`0.4773`), it missed more than half of departing employees (`Recall = 0.4468`).

---

## 12. Important Findings

Top 10 most influential predictive features from the primary **`GradientBoostingClassifier`** (predictive importance, **not** proof of causation):

| Rank | Feature | Importance |
| :---: | :--- | :---: |
| 1 | `MonthlyIncome` | 0.0976 |
| 2 | `Age` | 0.0739 |
| 3 | `DailyRate` | 0.0622 |
| 4 | `StockOptionLevel` | 0.0574 |
| 5 | `NumCompaniesWorked` | 0.0550 |
| 6 | `YearsWithCurrManager` | 0.0516 |
| 7 | `OverTime_Yes` | 0.0508 |
| 8 | `YearsAtCompany` | 0.0493 |
| 9 | `DistanceFromHome` | 0.0439 |
| 10 | `OverTime_No` | 0.0428 |

---

## 13. Installation Instructions

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter
```

---

## 14. How to Run the Notebook

1. Place `HR_Employee_Attrition (1).csv` in the same directory as `Employee_Attrition_Prediction.ipynb` (already present in this project folder).
2. Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook Employee_Attrition_Prediction.ipynb
   ```
3. Click **Kernel → Restart & Run All** to reproduce every chart, metric, and model comparison.

Or execute headlessly from the command line:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace Employee_Attrition_Prediction.ipynb
```

---

## 15. Repository Structure

```text
Employee_Attrition_Prediction/
│
├── Employee_Attrition_Prediction.ipynb
│
└── README.md
```

*(The original dataset `HR_Employee_Attrition (1).csv` is kept untouched in the local workspace so the notebook can run directly; it is not modified or overwritten.)*

---

## 16. Future Improvements

- **Probability threshold tuning** using Precision-Recall curves to match specific HR retention budgets.
- **Model explainability** with SHAP values for transparent, individual-level feature contributions.
- **Alternative resampling** (e.g., SMOTE inside cross-validation pipelines) to evaluate recall/precision trade-offs.
- **Fairness and bias auditing** across demographic attributes before any operational use.
- **Repeated stratified k-fold evaluation** to report confidence intervals for Recall, F1-score, and ROC-AUC.
