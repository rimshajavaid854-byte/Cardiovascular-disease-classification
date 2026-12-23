# Cardiovascular Disease Classification Using Elastic Net Logistic Regression and Random Forest

## 1. Project Overview

This project focuses on the development and evaluation of machine-learning models for classifying the presence or absence of cardiovascular disease (CVD) using demographic, clinical, and lifestyle characteristics.

Two classification approaches are investigated:

1. **Elastic Net Logistic Regression** – a regularised statistical classification method that combines L1 (Lasso) and L2 (Ridge) penalties.
2. **Random Forest** – an ensemble machine-learning method that combines multiple decision trees to identify potentially complex relationships between predictors and the outcome.

The primary objective is to compare the performance of these two approaches using a consistent dataset and a nested cross-validation framework.

**Important:** This is a cross-sectional classification study. The models classify existing cardiovascular disease status; they are not designed to predict future cardiovascular events.

## 2. Dataset Description

The analysis uses the publicly available **Cardiovascular Disease Dataset**, published by Akshat Shaw on Kaggle.

- **Dataset source:** Kaggle
- **Original observations:** 18,474
- **Original variables:** 14
- **Final observations after data cleaning:** 18,112
- **Candidate predictors:** 11
- **Outcome variable:** `cardio`

Dataset link:  
https://www.kaggle.com/datasets/akshatshaw7/cardiovascular-disease-dataset

### Variables Used

The analysis includes the following candidate predictors:

| Variable | Description |
|---|---|
| Age | Age of the individual |
| Gender | Gender category |
| Height | Height measurement |
| Weight | Weight measurement |
| Systolic Blood Pressure | Upper blood pressure reading |
| Diastolic Blood Pressure | Lower blood pressure reading |
| Cholesterol | Cholesterol category |
| Glucose | Glucose category |
| Smoking | Smoking status |
| Alcohol Intake | Alcohol consumption status |
| Physical Activity | Physical activity status |

**Outcome variable – `cardio`:**
- `0` = Absence of cardiovascular disease
- `1` = Presence of cardiovascular disease

## 3. Project Workflow

The project follows a structured analytical workflow.

### Phase 1: Data Loading and Inspection

- Importing the required Python libraries.
- Loading the original cardiovascular disease dataset.
- Examining the dataset dimensions, variable names, and data types.
- Inspecting the initial records and identifying potential data-quality issues.

### Phase 2: Data Cleaning and Preprocessing

- Examining missing values and data inconsistencies.
- Checking the distributions and validity of variables.
- Identifying and excluding observations during the data-cleaning process.
- Preparing the candidate predictors and binary outcome variable.
- Applying the required preprocessing procedures for model development.

The final analytical dataset contains 18,112 observations and 11 candidate predictors.

### Phase 3: Exploratory Data Analysis (EDA)

Exploratory analysis is used to understand the structure and characteristics of the dataset.

This phase includes:
- Descriptive statistical summaries.
- Frequency distributions of categorical variables.
- Examination of cardiovascular disease status.
- Comparison of relevant characteristics.
- Graphical exploration of predictor distributions and relationships.

### Phase 4: Model Development

Two models are developed and compared.

**A. Elastic Net Logistic Regression**

Elastic Net Logistic Regression combines L1 and L2 regularisation. It is used to model the binary outcome while controlling model complexity and addressing potential correlations among predictors.

The implementation uses:
- Logistic regression with the `saga` solver.
- Regularisation parameter (`C`).
- Elastic Net mixing parameter (`l1_ratio`).
- Hyperparameter optimisation through `GridSearchCV`.

**B. Random Forest**

Random Forest is an ensemble learning method that builds multiple decision trees and combines their predictions.

It is used to identify nonlinear patterns and potential interactions among the candidate predictors.

The implementation uses:
- Random Forest classification.
- Hyperparameter optimisation through `RandomizedSearchCV`.
- Eight randomly sampled hyperparameter configurations.
- ROC-AUC as the model-selection scoring measure.

### Phase 5: Nested Cross-Validation

To obtain an internal assessment of model performance and reduce the risk of optimistic evaluation, nested stratified cross-validation is used.

The validation framework consists of:

- **Outer loop:** Stratified 10-fold cross-validation.
- **Inner loop:** Stratified 5-fold cross-validation for hyperparameter tuning.

The inner loop selects suitable model hyperparameters, while the outer loop evaluates the resulting models on observations not used in the corresponding model-fitting process.

Preprocessing is incorporated into the modelling pipelines to help prevent information leakage between training and validation data.

### Phase 6: Model Performance Evaluation

The models are evaluated using multiple performance measures, including:

- Receiver Operating Characteristic – Area Under the Curve (ROC-AUC).
- Accuracy.
- Sensitivity (Recall).
- Specificity.
- Precision.
- F1-score.
- Brier score.
- Calibration assessment.

The classification threshold is considered in the evaluation of binary predictions, while probability-based measures assess the quality of predicted probabilities.

### Phase 7: Calibration Analysis

Calibration analysis examines how closely the predicted probabilities correspond to the observed outcome frequencies.

The assessment includes:
- Calibration plots.
- Calibration intercept.
- Calibration slope.
- Brier score.

These measures provide information beyond discrimination and help assess the reliability of the estimated probabilities.

### Phase 8: Decision Curve Analysis

Decision Curve Analysis (DCA) is used to examine the potential net benefit of the classification models across different probability thresholds.

The results are considered alongside relevant reference strategies, such as treating all individuals as positive or treating none as positive.

Because the dataset represents existing CVD status, DCA findings should be interpreted in the context of this classification task rather than as proof of clinical benefit for future-event prediction.

### Phase 9: Model Explainability Using SHAP

SHAP (SHapley Additive exPlanations) is used to investigate the contribution of individual predictors to Random Forest model predictions.

This analysis helps identify:
- The most influential predictors.
- The direction of predictor contributions to individual predictions.
- The relative importance of demographic, clinical, and lifestyle characteristics.

SHAP explanations describe model behaviour; they do not establish causal relationships.

### Phase 10: Subgroup Performance Assessment

Model performance is also examined across selected demographic subgroups, including gender and age categories, to explore whether performance differs between groups.

Subgroup findings are exploratory and should not be interpreted as a complete fairness assessment.

## 4. Main Findings

The analysis found that both models demonstrated useful discrimination in classifying cardiovascular disease status.

| Performance Measure | Elastic Net Logistic Regression | Random Forest |
|---|---:|---:|
| ROC-AUC | 78.83% | 79.61% |
| Accuracy | 72.78% | 73.52% |
| Brier Score | 0.188 | 0.183 |

Random Forest demonstrated slightly higher discrimination and accuracy, while Elastic Net showed calibration estimates closer to the ideal values.

SHAP analysis identified systolic blood pressure and age as particularly influential predictors in the Random Forest model.

These results indicate a modest performance difference between the two approaches rather than establishing that one model is universally superior.

## 5. Repository Structure

The repository contains the following project files:

```text
Cardiovascular-disease-classification/
│
├── README.md
│
├── Dataset Guide.txt
│
└── Risk_Prediction_Models_Project.ipynb
```

**File descriptions:**

- `README.md` – Project overview, methodology, workflow, and main findings.
- `Dataset Guide.txt` – Dataset source, variables, structure, and relevant documentation.
- `Risk_Prediction_Models_Project.ipynb` – Main executable Python notebook containing the analytical workflow and model implementation.

## 6. Tools and Technologies

The project is implemented in Python using a Jupyter/Google Colab notebook environment.

The analytical workflow uses Python libraries for:

- Data manipulation and analysis.
- Numerical computations.
- Statistical and machine-learning modelling.
- Cross-validation and hyperparameter optimisation.
- Data visualisation.
- Model evaluation and explainability.

The principal modelling framework is based on Scikit-learn, with SHAP used for model interpretation.

## 7. Reproducibility

The original dataset can be accessed through its public Kaggle source. The analytical notebook and dataset documentation are provided in this repository.

To reproduce the analysis:

1. Download the original dataset from Kaggle.
2. Open the project notebook in Google Colab or a compatible Jupyter environment.
3. Upload or specify the path to the downloaded dataset as required by the notebook.
4. Install any required Python packages that are not already available.
5. Execute the notebook cells in sequence.

The notebook contains the data-processing, model-development, validation, and evaluation procedures.

## 8. Limitations

- The study uses a secondary cross-sectional dataset.
- The dataset may not represent all populations or healthcare settings.
- External validation on an independent dataset was not performed.
- The classification threshold may require further assessment for a specific application.
- SHAP explanations indicate model behaviour, not causal effects.
- Further validation and fairness assessment are required before considering real-world healthcare use.

## 9. Conclusion

This project provides a comparative analysis of Elastic Net Logistic Regression and Random Forest for classifying existing cardiovascular disease status. By combining data preprocessing, exploratory analysis, nested cross-validation, performance evaluation, calibration, decision curve analysis, and SHAP-based interpretation, the project provides a structured framework for examining the performance and behaviour of two different classification approaches.

## 10. Author

**Rimsha Javaid**  
Department of Statistics  
University of Gujrat  

**GitHub Repository:**  
https://github.com/rimshajavaid854-byte/Cardiovascular-disease-classification
