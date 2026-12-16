# Machine Learning Lab Examination — Roll No. 26901336

This submission contains three executed Jupyter notebooks, their datasets, supporting visualizations, and the Python dependency list.

## Repository structure

```text
26901336/
├── README.md
├── requirements.txt
├── easy.ipynb
├── moderate.ipynb
├── hard.ipynb
├── advertising.csv
├── winequality-red.csv
├── insurance.csv
└── graphs/
    ├── easy_target_distribution.png
    ├── easy_correlation_matrix.png
    ├── easy_actual_vs_predicted.png
    ├── moderate_quality_distribution.png
    ├── moderate_alcohol_distribution.png
    ├── moderate_knn_validation_mae.png
    ├── moderate_ols_knn_actual_vs_predicted.png
    ├── hard_medical_charges_distribution.png
    ├── hard_precision_recall_and_confusion_matrices.png
    └── hard_confusion_matrices.png
```

## Q1 — Easy: Ordinary Least Squares (OLS)

**Objective:** Fit an OLS multiple linear regression model and compare actual and predicted values.

**Dataset note:** The official question specifies the Kaggle Advertising dataset with `TV`, `radio`, and `sales`. The available advertising CSV supplied for this implementation is a different advertising-click dataset (1,000 rows) and does not contain those columns. To complete the practical using the supplied file, the notebook adapts the exercise to predict `Clicked on Ad` from five numerical predictors. This is a linear probability model, not the original sales-prediction task; OLS predictions can fall outside the 0–1 range.

**Method:** The notebook performs exploratory analysis, creates an 80:20 train-test split, estimates OLS coefficients using least squares, and evaluates predictions with MAE, MSE, RMSE, and R-squared.

**Recorded test results:** MAE = 0.175109; RMSE = 0.250617; R-squared = 0.745687.

**Visualizations:**

![Target distribution](graphs/easy_target_distribution.png)

![Correlation matrix](graphs/easy_correlation_matrix.png)

![Actual vs predicted](graphs/easy_actual_vs_predicted.png)

## Q2 — Moderate: Red Wine Quality Regression

**Objective:** Predict numeric wine quality using OLS and K-nearest-neighbours (KNN) regression.

**Method:** The notebook removes duplicate rows, creates the `free_total_so2_ratio` feature, uses a training/validation split to compare OLS and KNN, scales features for KNN, and selects `k` using validation MAE. The selected KNN value is k = 3.

**Validation results:** OLS MAE = 0.541197; KNN (k = 3) MAE = 0.544343.

**Test results:**

| Model | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| OLS | 0.501497 | 0.654585 | 0.395103 |
| KNN (k = 3) | 0.561275 | 0.750272 | 0.205331 |

**Visualizations:**

![Wine quality distribution](graphs/moderate_quality_distribution.png)

![Alcohol distribution](graphs/moderate_alcohol_distribution.png)

![KNN validation tuning](graphs/moderate_knn_validation_mae.png)

![OLS and KNN actual vs predicted](graphs/moderate_ols_knn_actual_vs_predicted.png)

Dataset: [Red Wine Quality — Kaggle](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)

## Q3 — Hard: High Medical-Cost Classification

**Objective:** Classify whether a medical insurance charge is high using Logistic Regression and Linear SVM.

**Method:** The notebook removes duplicate rows and defines the high-cost threshold from the 75th percentile of the training partition only (16,450.8947). The original `charges` column is excluded from the predictors to prevent target leakage. Numerical and categorical features are preprocessed using pipelines. The regularization parameter `C` is tuned with stratified 3-fold cross-validation using average precision, and the decision threshold is selected on validation data using F1.

**Cross-validation results:** Best C = 1.0 for Logistic Regression (CV PR-AUC = 0.830960); best C = 0.1 for Linear SVM (CV PR-AUC = 0.836613).

**Test results:**

| Model | PR-AUC / Average Precision | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.899428 | 0.983051 | 0.816901 | 0.892308 | 0.947761 |
| Linear SVM | 0.886246 | 0.982759 | 0.802817 | 0.883721 | 0.944030 |

**Visualizations:**

![Medical charges distribution](graphs/hard_medical_charges_distribution.png)

![Precision recall and confusion matrix visualizations](graphs/hard_precision_recall_and_confusion_matrices.png)

![Confusion matrices](graphs/hard_confusion_matrices.png)

Dataset: [Medical Cost Personal — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

## Dataset sources

- [DS03 Advertising — Kaggle](https://www.kaggle.com/datasets/tbyrnes/advertising) (official question dataset; see Q1 adaptation note).
- [DS09 Red Wine Quality — Kaggle](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009).
- [DS01 Medical Cost Personal — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance).

## Requirements and execution

The CSV files are included in this folder. Install the dependencies:

```bash
pip install -r requirements.txt
```

Open each notebook in Jupyter Notebook or JupyterLab and run the cells from top to bottom. The notebooks include the code, outputs, metrics, and plots. Save the notebooks after execution to retain the outputs.

## Submission checklist

- [x] Three notebooks included.
- [x] Dataset CSV files included.
- [x] `requirements.txt` included.
- [x] Graph PNG files exported from the notebook's saved outputs and included under `graphs/`.
- [x] README includes methods, recorded metrics, interpretations/context, and dataset sources.
