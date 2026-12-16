# Machine Learning Laboratory Examination – 2026

This repository contains the three Jupyter Notebook practicals submitted for the Machine Learning Laboratory Examination. Each notebook includes data inspection, preprocessing, model implementation, evaluation, visualizations, and a brief interpretation of the results.

> **Important dataset note for Q1:** The examination question specifies the DS03 Advertising dataset (`Advertising.csv`) and asks for multiple OLS regression using **TV and radio expenditure to predict sales**. The CSV supplied for the implementation (`advertising(1).csv`) is an advertising-click dataset and contains `Clicked on Ad`, not `TV`, `radio`, or `sales`. Therefore, the current Q1 notebook is an explicitly labelled adaptation using OLS as a Linear Probability Model. It should not be represented as an exact implementation of the original DS03 sales-prediction task. If the official DS03 CSV becomes available, replace the adapted analysis with the specified TV/radio-to-sales experiment.

---

## Repository contents

```text
ML-Lab-Exam/
│
├── easy.ipynb
├── moderate.ipynb
├── hard.ipynb
├── README.md
├── requirements.txt
│
└── graphs/
    ├── easy_actual_vs_predicted.png
    ├── moderate_quality_distribution.png
    ├── moderate_knn_validation_mae.png
    ├── moderate_ols_actual_vs_predicted.png
    ├── moderate_knn_actual_vs_predicted.png
    ├── hard_logistic_confusion_matrix.png
    ├── hard_svm_confusion_matrix.png
    └── hard_precision_recall_curve.png
```

The notebooks should be committed **after execution**, with their output cells retained. The `graphs/` directory contains exported copies of selected notebook figures so that they are also visible directly on the GitHub README page.

---

## Practical 1 – Easy: Multiple Linear Regression using OLS

**Notebook:** `easy.ipynb`

### Objective
Demonstrate multiple linear regression using the available advertising-click dataset. The notebook uses numerical predictors to estimate the binary `Clicked on Ad` target with an Ordinary Least Squares (OLS) model. Since the target is binary, this implementation is a Linear Probability Model adaptation rather than the original DS03 sales-regression task.

### Methodology
- Load the CSV file and inspect its structure.
- Select numerical input features: Daily Time Spent on Site, Age, Area Income, Daily Internet Usage, and Male.
- Select `Clicked on Ad` as the target.
- Split the data into training and testing sets using an 80:20 ratio.
- Add an intercept column to the feature matrix.
- Estimate OLS coefficients using `numpy.linalg.lstsq`.
- Generate predictions for the test set.
- Plot actual values against predicted values and interpret the coefficient signs.

### Main visualization

![Easy practical – Actual versus predicted values](graphs/easy_actual_vs_predicted.png)

**Interpretation:** The scatter plot compares the actual binary target values with the continuous values predicted by OLS. Since OLS is being applied to a binary target, predictions are not restricted to the interval [0, 1]. Logistic Regression would be a more appropriate model for a binary classification task.

### Dataset source
- Official examination catalogue: [DS03 – Advertising dataset on Kaggle](https://www.kaggle.com/datasets/tbyrnes/advertising)
- Dataset currently used for the adapted notebook: the supplied `advertising(1).csv` file. Its source should be recorded from the original download location if available.

---

## Practical 2 – Moderate: OLS and KNN Regression

**Notebook:** `moderate.ipynb`

### Objective
Predict the numerical quality score of red wine using physicochemical measurements. Compare a linear OLS regression model with a distance-based K-Nearest Neighbours (KNN) regression model.

### Methodology
- Load the Red Wine Quality dataset and inspect the data.
- Remove exact duplicate records.
- Explore the target and selected feature distributions.
- Create a feature named `free_total_so2_ratio` using free and total sulfur dioxide.
- Split the data into training and testing sets.
- Create a validation split from the training data.
- Fit OLS using `numpy.linalg.lstsq`.
- Standardize KNN features using `StandardScaler`, fitting the scaler only on the fitting partition.
- Evaluate the specified candidate values of `k` using validation MAE.
- Select the best `k`, refit the final models on the complete training partition, and evaluate them on the held-out test set.
- Report MAE, RMSE, and R² for both models.

### Visualizations

**Wine quality distribution**

![Moderate practical – Wine quality distribution](graphs/moderate_quality_distribution.png)

**KNN hyperparameter selection**

![Moderate practical – Validation MAE for different k values](graphs/moderate_knn_validation_mae.png)

**OLS predictions**

![Moderate practical – OLS actual versus predicted values](graphs/moderate_ols_actual_vs_predicted.png)

**KNN predictions**

![Moderate practical – KNN actual versus predicted values](graphs/moderate_knn_actual_vs_predicted.png)

### Interpretation
- The quality distribution shows how the target values are represented in the dataset.
- The KNN validation curve shows how prediction error changes with the number of neighbours. The selected `k` is the value with the lowest validation MAE among the tested candidates.
- The actual-versus-predicted plots help assess how closely each model's predictions follow the observed quality values.
- The final comparison should be based on the test metrics printed by the executed notebook. Lower MAE and RMSE indicate smaller prediction errors; a higher R² indicates that more target variation is explained by the model.

### Dataset source
- [DS09 – Red Wine Quality dataset on Kaggle](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)
- Original dataset reference: [UCI Machine Learning Repository – Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)

---

## Practical 3 – Hard: High-Cost Insurance Classification

**Notebook:** `hard.ipynb`

### Objective
Classify insurance records into high-cost and non-high-cost categories. The high-cost threshold is defined using the 75th percentile of insurance charges in the training partition. Logistic Regression and Linear Support Vector Machine (SVM) are compared.

### Methodology
- Load the Medical Cost Personal dataset and inspect its columns and data types.
- Remove exact duplicate records.
- Split the original data into training and testing partitions.
- Calculate the 75th percentile of `charges` using training data only.
- Create a binary target: 1 for charges greater than or equal to the training threshold, otherwise 0.
- Remove the original `charges` column from the predictors to prevent target leakage.
- Impute and standardize numerical features.
- Impute and one-hot encode categorical features.
- Use a preprocessing/model Pipeline and stratified 3-fold cross-validation to tune `C`.
- Select a separate decision threshold for each model using validation scores and F1-score.
- Refit the selected models on the complete training partition.
- Evaluate the test set using Average Precision (AP), precision, recall, F1-score, and accuracy.

### Visualizations

**Logistic Regression confusion matrix**

![Hard practical – Logistic Regression confusion matrix](graphs/hard_logistic_confusion_matrix.png)

**Linear SVM confusion matrix**

![Hard practical – Linear SVM confusion matrix](graphs/hard_svm_confusion_matrix.png)

**Precision–Recall comparison**

![Hard practical – Precision Recall curves](graphs/hard_precision_recall_curve.png)

### Interpretation
- The confusion matrices show the correct and incorrect predictions for each class.
- The Precision–Recall curves show the trade-off between precision and recall at different score thresholds.
- Average Precision summarizes the precision–recall performance. It is particularly useful when the positive class is less frequent than the negative class.
- The validation-selected threshold is used for final test predictions; the test set is not used to select the threshold or tune hyperparameters.
- Compare the printed test metrics to discuss which model is more suitable for identifying high-cost insurance records.

### Dataset source
- [DS01 – Medical Cost Personal dataset on Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

---

## Results summary

The notebooks print the actual validation and test results when executed. Enter the values from the final executed notebook outputs in the table below; do not estimate or manually invent metric values.

| Practical | Model | Metrics to report |
|---|---|---|
| Easy | OLS / Linear Probability Model | Coefficients; test prediction plot; optionally MAE, RMSE and R² if calculated in the notebook |
| Moderate | OLS | Test MAE, RMSE, R² |
| Moderate | KNN Regression | Selected `k`; validation MAE; test MAE, RMSE, R² |
| Hard | Logistic Regression | Best `C`; selected threshold; test Average Precision, precision, recall, F1, accuracy |
| Hard | Linear SVM | Best `C`; selected threshold; test Average Precision, precision, recall, F1, accuracy |

---

## Dataset files

Place the CSV files in the same directory as the notebooks, or update the file paths in the notebooks to match your local folder structure.

Expected filenames:

```text
advertising(1).csv
winequality-red.csv
insurance.csv
```

The Q1 file currently used is an adapted advertising-click dataset. The official Q1 examination dataset is the DS03 Advertising dataset linked above.

---

## Installation and execution

### 1. Create and activate a virtual environment (recommended)

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open and run the notebooks in the following order:

1. `easy.ipynb`
2. `moderate.ipynb`
3. `hard.ipynb`

Run all cells from top to bottom. Keep the executed output cells in each notebook before committing it to GitHub.

---

## Exporting notebook charts for the README

The README uses relative image paths such as `graphs/easy_actual_vs_predicted.png`. To make the charts appear on GitHub:

1. Create a folder named `graphs` in the repository.
2. Save the relevant figures from each notebook into that folder.
3. Use `plt.savefig()` before `plt.show()` in the corresponding plotting cell.
4. Keep the filenames exactly the same as those referenced in this README.
5. Commit both the README and the `graphs/` folder.

Example:

```python
from pathlib import Path
Path("graphs").mkdir(exist_ok=True)

plt.tight_layout()
plt.savefig(
    "graphs/easy_actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
```

Use the same pattern for the other figures, changing the filename to match the relevant chart.

---

## Reproducibility and submission checklist

- [ ] All three notebooks execute from top to bottom without errors.
- [ ] Executed notebook outputs are retained.
- [ ] Dataset sources are documented.
- [ ] EDA, preprocessing, model implementation, and evaluation are included.
- [ ] Charts are saved in the `graphs/` directory and visible in this README on GitHub.
- [ ] Each chart has a short interpretation.
- [ ] Actual metric values are copied from the final notebook outputs into the results summary.
- [ ] `requirements.txt` is included.
- [ ] The README and all notebooks are committed to the required roll-number folder.

