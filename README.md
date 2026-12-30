# Medical Insurance Cost Prediction

A machine learning portfolio project that estimates medical insurance charges from demographic and lifestyle-related features. The workflow includes data inspection, exploratory data analysis, preprocessing, regression model comparison, hyperparameter tuning, evaluation, and a local Streamlit application.

> **Disclaimer:** This project is for educational and portfolio purposes only. Predictions are estimates from a sample dataset, not insurance quotations or underwriting decisions.

## Objectives
- Explore patterns associated with medical insurance charges.
- Clean and prepare data for regression modeling.
- Compare Linear Regression, Decision Tree, Random Forest, and Gradient Boosting.
- Tune Gradient Boosting with 5-fold cross-validation.
- Evaluate on a held-out test set.
- Provide a local Streamlit interface.

## Dataset
The dataset has 2,772 rows and 7 columns: age, sex, bmi, children, smoker, region, and charges (target). No missing values were found. Exact duplicate removal reduced the dataset to 1,337 rows (1,435 duplicates removed). This is a modeling assumption: identical records should be investigated before deletion in real insurance systems because they may represent distinct people.

The raw dataset is not included yet. Add it only if the source and license permit redistribution.

## Methodology
1. Data loading, schema inspection, descriptive statistics, missing-value and duplicate checks.
2. Exploratory analysis of distributions, category counts, feature relationships, group-level charges, and correlations.
3. 80/20 train-test split with random_state=42.
4. StandardScaler for numerical features and OneHotEncoder for categorical features.
5. Preprocessing and estimator combined in a scikit-learn Pipeline to reduce data leakage risk.
6. Comparison of Linear Regression, Decision Tree, Random Forest, and Gradient Boosting.
7. GridSearchCV with 5-fold cross-validation and R² scoring.
8. Export of the fitted pipeline and local Streamlit inference interface.

## Model performance
Tuned Gradient Boosting results on the held-out test set:

| Metric | Result |
|---|---:|
| Test R² | **0.8982** |
| MAE | **2,574.88** |
| RMSE | **4,324.34** |
| Best 5-fold CV R² | **0.8448** |

R² indicates that the model explains approximately 89.82% of the variance in the test target. MAE and RMSE use the same monetary units as the dataset charges.

Best parameters:
- learning_rate: 0.03
- max_depth: 2
- min_samples_leaf: 2
- min_samples_split: 2
- n_estimators: 200
- subsample: 0.8

Tuning improved the cross-validation result but did not improve every held-out test metric compared with the earlier untuned model. Metrics should be interpreted together. The most influential feature reported was smoker_yes; this is a learned association, not proof of causation.

## Example prediction
Example profile: age 35, female, BMI 28.5, 2 children, smoker yes, southeast region. The model produced an estimated charge of approximately **$21,780.73** in the project environment.

## Run locally
1. Clone the repository:
   git clone https://github.com/dandisatriaap-cyber/-insurance-cost-prediction.git
   cd -insurance-cost-prediction

2. Create a virtual environment:
   py -m venv .venv
   .venv\Scripts\activate

3. Install dependencies:
   python -m pip install -r requirements.txt

4. Place insurance_cost_prediction_model.joblib in the project root.

5. Run:
   python -m streamlit run app.py

6. Open http://localhost:8501.

The trained model artifact is required and is not included in this initial commit yet.

## Repository contents
- app.py — Streamlit application.
- requirements.txt — Python dependencies.
- notebooks/ — location for the completed analysis notebook.
- images/ — location for application screenshots.
- insurance_cost_prediction_model.joblib — trained pipeline to be added.

## Technology
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit, and Google Colab.

## Limitations and next steps
- The dataset is relatively small and may not represent all insurance customers.
- The model may not generalize to other insurers, countries, pricing systems, or time periods.
- Duplicate removal should be validated against the original data collection process.
- Further work: residual analysis, subgroup error analysis, external validation, uncertainty estimation, and model monitoring.
- Do not use this model for real pricing or underwriting without appropriate domain validation and governance.

## Author
**Dandi Satria Adi Prayoga**
