# Insurance Purchase Prediction & Pricing Strategy Analysis

This repository contains a comprehensive data science pipeline for predicting user purchase behavior and evaluating pricing strategies using statistical inference. The project is focused on the insurance sector, where identifying potential buyers and optimizing price sensitivity is key to profitability.

## 📌 Project Overview
The project is divided into two primary analytical phases:

### 1. Predictive Modeling (User Conversion)
* **Objective:** Building a binary classifier to distinguish between "Buyers" and "Non-Buyers" based on insurance comparison behavior.
* **Techniques:** 
    * Advanced Feature Engineering (30+ features including Price Spreads, Rank Alignment, and User Loyalty Scores).
    * Handling Imbalanced Data (XGBoost with `scale_pos_weight`).
    * Model Interpretation using **SHAP** and **Partial Dependence Plots (PDP)**.
* **Tech Stack:** Python, XGBoost, Scikit-learn, Pandas, Matplotlib/Seaborn.

### 2. Statistical A/B Testing
* **Objective:** Evaluating three different pricing policies to maximize conversion and benefit per user.
* **Methods:**
    * Frequentist Testing: Chi-Square and Z-tests.
    * Advanced Inference: **Bootstrap** simulations and **Bayesian Inference** (Beta Distribution).
    * Metrics: Conversion Rate (CR) and Benefit-per-User.

## 📁 Repository Structure
* `data_preprocessing.py`: Cleaning raw session data and handling nested JSON-like features.
* `feature_engineering.py`: Logic for creating behavioral and price-related features.
* `modeling_xgboost.ipynb`: Model training, hyperparameter tuning, and explainability.
* `ab_testing_analysis.ipynb`: Statistical tests and Bayesian comparison of experiments.

## 🔒 Confidentiality Note
Please note that the dataset used in this project is confidential and is **not included** in this repository. The provided scripts and notebooks are intended to demonstrate the analytical methodology, feature engineering logic, and the statistical framework used in the study.

## 👤 Author
**Reza Moradi**  
Senior Data Scientist
