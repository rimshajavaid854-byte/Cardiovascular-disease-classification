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
- Inspect
