# Machine Learning Lab Examination — Roll No. 26901336

This folder contains the submission documentation and the location reserved for exported notebook graphs.

## Submission contents

- `README.md` — overview of the three practical tasks, methods, datasets, and execution guidance.
- `requirements.txt` — Python dependencies.
- `graphs/` — place the actual PNG charts exported from the executed notebooks here.
- `*.ipynb` — add the three executed notebooks in this same folder before submission.

## Practical tasks

### Q1 — Multiple Linear Regression (adapted dataset)

The official DS03 task specifies the Advertising dataset with `TV`, `radio`, and `sales`. The available file used for the implementation is an advertising-click dataset with different columns. Therefore, the notebook adapts the exercise by fitting an ordinary least-squares linear model to predict `Clicked on Ad` from numerical user/session features. This is an adaptation, not an exact reproduction of the official sales-regression task. OLS on a binary target is a linear probability model; logistic regression is generally more suitable for binary classification.

### Q2 — Red Wine Quality Regression

The notebook predicts numeric wine quality using OLS and K-nearest-neighbours regression. It engineers the free-to-total sulfur dioxide ratio, selects `k` using validation MAE, and compares model performance using regression metrics.

Dataset: [Red Wine Quality — Kaggle](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)

### Q3 — Medical Cost / High-Cost Classification

The notebook creates a high-cost binary target using the 75th percentile of training-set charges. It compares Logistic Regression and Linear SVM, tunes `C` using stratified 3-fold cross-validation, evaluates PR-AUC, and selects a decision threshold using validation scores.

Dataset: [Medical Cost Personal — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

## Dataset references

- [Official DS03 Advertising dataset — Kaggle](https://www.kaggle.com/datasets/tbyrnes/advertising)
- [DS09 Red Wine Quality — Kaggle](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)
- [DS01 Medical Cost Personal — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

## Graphs

Export the plots from the executed notebooks as PNG files and save them inside `graphs/`. Suggested filenames:

- `easy_actual_vs_predicted.png`
- `moderate_quality_distribution.png`
- `moderate_knn_validation_mae.png`
- `moderate_ols_actual_vs_predicted.png`
- `moderate_knn_actual_vs_predicted.png`
- `hard_logistic_confusion_matrix.png`
- `hard_svm_confusion_matrix.png`
- `hard_precision_recall_curve.png`

**Important:** The filenames above are suggested names only. No chart images are included in this scaffold, so this README intentionally does not embed broken image links. Add the real PNG files exported from your notebook outputs before linking them here.

## Running the notebooks

1. Open this folder in Jupyter Notebook or JupyterLab.
2. Keep the required CSV datasets in the same folder as the notebooks, or update the dataset paths in the notebooks.
3. Install dependencies using:

   ```bash
   pip install -r requirements.txt
   ```

4. Open each notebook and use **Run All**. Save the notebook after all cells execute successfully, so code, outputs, metrics, and plots remain visible.

## Final submission checklist

- [ ] Three executed notebooks (`easy.ipynb`, `moderate.ipynb`, `hard.ipynb`).
- [ ] `requirements.txt`.
- [ ] Dataset source links and preprocessing explanations.
- [ ] Actual charts exported into `graphs/`.
- [ ] Results and interpretations visible in the notebooks.
