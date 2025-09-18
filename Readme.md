This project predicts the likelihood of a customer defaulting on a loan using machine learning. 
It includes data preprocessing, feature engineering, model training with pipelines, 
interpretability using SHAP, and deployment via FastAPI and Streamlit.

## Dataset
- The project uses the **Lending Club Dataset**.
- Features include:
  - `loan_amnt`: Loan amount requested
  - `annual_inc`: Annual income
  - `dti`: Debt-to-income ratio
  - `int_rate`: Interest rate
  - Other credit-related features

  ## Features
- Data Preprocessing & Feature Engineering
- Machine Learning Pipeline for training & predictions
- Hyperparameter tuning with Optuna
- Model interpretability with SHAP
- FastAPI deployment
- Streamlit interactive frontend
- Evaluation metrics: Accuracy, ROC-AUC, Gini, KS Statistic