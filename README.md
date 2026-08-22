# Student Performance Predictor

## Overview
An end-to-end machine learning pipeline designed to predict student academic outcomes based on behavioral and historical data. This project demonstrates a complete data science workflow, from raw data generation and preprocessing to hyperparameter optimization and model explainability.

## Key Features
* **Optimized ML Pipeline:** Architected an object-oriented pipeline utilizing `StandardScaler` and a `RandomForestRegressor`, with hyperparameters rigorously tuned via Grid Search to maximize predictive accuracy ($R^2$).
* **Automated Data Engineering:** Implemented automated data cleaning, missing value imputation, and exploratory data analysis (EDA) to ensure high-quality model inputs.
* **Model Explainability (SHAP):** Integrated SHAP (SHapley Additive exPlanations) to interpret complex feature interactions, proving mathematically which variables (e.g., study hours, prior marks) act as the dominant drivers of academic success.
* **Persistent Database Logging:** Engineered a lightweight SQLite relational database to persistently log user inputs from the interactive CLI and track historical prediction queries.
* **Interactive CLI Tool:** Categorizes continuous raw score predictions into standardized, actionable academic performance bands (e.g., Distinction, First Class).

## Tech Stack
* **Language:** Python
* **Machine Learning:** Scikit-Learn, Pandas, NumPy, SHAP
* **Data Visualization:** Matplotlib
* **Database:** SQLite

## Background
This project was developed to showcase an applied understanding of end-to-end data pipelines, emphasizing software engineering best practices within machine learning, such as modular code architecture and ensuring model interpretability.
