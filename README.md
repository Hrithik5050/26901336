# Machine Learning Lab Examination – 2026

**Roll Number:** 26901336

## 1. Introduction

This repository contains the implementation of three machine learning problems as part of the Machine Learning Lab examination. The objective is to apply fundamental machine learning algorithms to real-world datasets and understand the complete process of model development, from data exploration to performance evaluation.

The implementation is divided into three Jupyter Notebooks: Easy, Moderate, and Hard. Each notebook focuses on a different machine learning problem and demonstrates data preprocessing, feature engineering, model implementation, training, evaluation, and visualization using Python.

## 2. Repository Structure

```text
26901336/
│
├── easy.ipynb
├── moderate.ipynb
├── hard.ipynb
│
├── advertising(1).csv
├── winequality-red.csv
├── insurance.csv
│
├── README.md
└── requirements.txt
```

## 3. Problem Descriptions

### Question 1: Easy – Multiple Linear Regression

**Notebook:** `easy.ipynb`

**Dataset:** Advertising Dataset

**Objective:** To implement Multiple Linear Regression using the available advertising dataset.

This notebook explores the relationship between numerical advertising-related features and the target variable `Clicked on Ad`. The dataset includes attributes such as daily time spent on the website, age, area income, and daily internet usage.

The implementation includes exploratory data analysis, selection of numerical features, and model development using the Ordinary Least Squares (OLS) method. Regression coefficients are examined to understand the relationship between input variables and the predicted target. Actual and predicted values are also visualized for model interpretation.

**Concepts covered:**
- Exploratory Data Analysis (EDA).
- Multiple Linear Regression.
- Ordinary Least Squares (OLS).
- Regression coefficient interpretation.
- Actual versus predicted value visualization.

**Dataset clarification:** The provided dataset contains advertising-click information rather than the conventional TV, radio, and sales variables. Therefore, the available numerical features are used to predict `Clicked on Ad` using OLS as a linear probability model.

### Question 2: Moderate – Regression Using OLS and KNN

**Notebook:** `moderate.ipynb`

**Dataset:** Red Wine Quality Dataset

**Objective:** To predict red wine quality using OLS Regression and K-Nearest Neighbors (KNN) Regression.

This notebook uses physicochemical properties of red wine to predict its numerical quality score. The dataset includes features such as acidity, residual sugar, chlorides, sulfur dioxide, density, pH, sulphates, and alcohol content.

The implementation begins with data exploration and duplicate record removal. A new feature, the free-to-total sulfur dioxide ratio, is created through feature engineering. The dataset is divided into training and testing partitions, with an additional validation partition used for model selection.

OLS regression is implemented using NumPy's least-squares method. KNN Regression is then applied using different values of *k*. StandardScaler is used because KNN is a distance-based algorithm. The optimal value of *k* is selected based on validation Mean Absolute Error (MAE).

Finally, both models are compared on the same test dataset using appropriate regression evaluation metrics.

**Concepts covered:**
- Data preprocessing and duplicate removal.
- Feature engineering.
- OLS Regression.
- KNN Regression.
- Feature scaling using StandardScaler.
- Hyperparameter tuning using validation MAE.
- Model evaluation using MAE, RMSE, and R².
- Actual versus predicted value visualization.

### Question 3: Hard – Binary Classification Using Logistic Regression and SVM

**Notebook:** `hard.ipynb`

**Dataset:** Medical Cost Personal Dataset (Insurance Dataset)

**Objective:** To classify insurance records into high-cost and non-high-cost categories using Logistic Regression and Linear Support Vector Machine (SVM).

This notebook focuses on binary classification using personal and insurance-related information, including age, sex, BMI, number of children, smoking status, region, and medical charges.

A binary target variable is created using the 75th percentile of medical charges calculated from the training data. Records with charges greater than or equal to this threshold are classified as high-cost records, while the remaining records belong to the other category.

The original medical charges column is excluded from the input features to prevent target leakage. Numerical and categorical features are processed separately using appropriate imputation, scaling, and encoding techniques.

Two classification algorithms are implemented:

**1. Logistic Regression:** Used to estimate the probability of an insurance record belonging to the high-cost category.

**2. Linear Support Vector Machine (SVM):** Used to identify a separating hyperplane between the two classification categories.

The regularization parameter C is tuned using stratified three-fold cross-validation. Average Precision (AP), which summarizes the precision-recall curve, is used for model selection. Decision thresholds are selected using validation data based on the F1-score.

The final models are evaluated using PR-AUC, precision, recall, F1-score, and accuracy. Precision-recall curves and confusion matrices are also used to visualize classification performance.

**Concepts covered:**
- Binary target creation using the 75th percentile.
- Prevention of target leakage.
- Data preprocessing and feature transformation.
- Logistic Regression.
- Linear Support Vector Machine.
- Stratified three-fold cross-validation.
- Hyperparameter tuning using C.
- Decision-threshold selection.
- PR-AUC, precision, recall, F1-score, and accuracy.
- Confusion matrix and precision-recall curve visualization.

## 4. Overall Machine Learning Workflow

The following workflow represents the general methodology followed throughout the three implementations.

```text
          Dataset
             |
             v
      Data Loading
             |
             v
   Exploratory Data Analysis
             |
             v
    Data Preprocessing
             |
             v
    Feature Engineering
             |
             v
    Training and Testing Split
             |
             v
    Model Implementation
             |
             v
    Model Training and Tuning
             |
             v
      Model Evaluation
             |
             v
   Results and Visualization
             |
             v
      Final Observations
```

## 5. Technologies and Libraries Used

The following Python libraries are used throughout the implementations:

| Library | Application |
|---|---|
| Python | Primary programming language |
| NumPy | Numerical operations and mathematical computations |
| Pandas | Data loading, manipulation, and preprocessing |
| Matplotlib | Data visualization and plotting |
| Seaborn | Statistical data visualization |
| Scikit-learn | Machine learning algorithms, preprocessing, and evaluation |
| Jupyter Notebook | Interactive implementation and documentation |

## 6. Experimental Methodology

The experiments follow a structured methodology to ensure consistency and reproducibility.

- **Data Exploration:** Understanding dataset structure, feature distributions, and target variables.
- **Data Cleaning:** Identifying and handling duplicate records and missing or invalid values.
- **Data Splitting:** Using an 80:20 training-testing split with a fixed random state of 42.
- **Feature Engineering:** Creating additional meaningful features where required.
- **Model Implementation:** Applying appropriate regression and classification algorithms.
- **Model Selection:** Using validation data and cross-validation for hyperparameter selection.
- **Performance Evaluation:** Evaluating final models on independent test data.
- **Visualization:** Presenting results through graphs, plots, and performance comparisons.

## 7. Learning Outcomes

The practical implementations demonstrate the following learning outcomes:

1. Understanding the complete machine learning workflow.
2. Performing exploratory data analysis and data preprocessing.
3. Implementing regression and classification algorithms.
4. Understanding OLS, KNN, Logistic Regression, and SVM.
5. Applying feature engineering and feature scaling.
6. Performing hyperparameter tuning and cross-validation.
7. Understanding appropriate regression and classification evaluation metrics.
8. Interpreting model performance through visualizations.
9. Comparing different machine learning algorithms for predictive tasks.

## 8. Conclusion

This examination work provides practical exposure to important machine learning techniques through three different problems involving regression and classification.

The implementations demonstrate how raw datasets can be explored, processed, transformed, and used to develop predictive models. They also highlight the importance of appropriate model selection, validation strategies, performance evaluation, and result interpretation.

Overall, these experiments strengthen the practical understanding of machine learning algorithms and their implementation using Python.
