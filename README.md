# UTP Data Science Assignments 📊

Welcome to my repository for Data Science assignments at Universiti Teknologi PETRONAS (UTP). 

## Current Project: kNN for Personal Loan Prediction (Assignment 2)

This repository contains the R script for predicting personal loan acceptance using the k-Nearest Neighbors (kNN) algorithm. The analysis compares both Standard kNN and Weighted kNN models to find the most accurate predictions based on customer data.

### 🛠️ Technologies & Packages Used
* **Language:** R
* **Libraries:** `readxl`, `caret`, `class`, `kknn`, `ggplot2`

### 📂 Files Included
* `full_code_data_sciences_group_p...R`: The main R script containing the complete workflow, from data preprocessing to cross-validation.

### 📈 Analysis Overview
The script executes the following machine learning pipeline:
1.  **Data Preprocessing:** Cleaning data, removing unnecessary identifiers, and standardizing predictors.
2.  **Exploratory Data Analysis (EDA):** Visualizing the class distribution of loan acceptances.
3.  **Standard kNN:** Testing multiple *k* values to find the optimal parameter and evaluating it with a confusion matrix.
4.  **Weighted kNN:** Implementing a distance-weighted approach (triangular kernel) and optimizing its *k* value.
5.  **Model Comparison:** Evaluating models based on Accuracy, Precision, Recall, and F1-Score.
6.  **Cross-Validation:** Using 5-fold CV to ensure model robustness.

-----------------------------------------------------
*Developed by Muhammad Firdaus Zahin Bin Nurus Sham*
