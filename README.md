# Comparative-Analysis-of-Machine-Learning-Models-for-Predicting-Online-Shoppers-Purchase-Intention
# 🛒 Predicting Online Shoppers' Purchase Intention

*Comparative Analysis of Machine Learning Models for Predicting Online Shoppers' Purchase Intention*

## 📌 Overview
Most visitors to an online store leave without buying anything. This project uses Machine Learning to predict whether a website visit will end in a purchase, based on the visitor's browsing behaviour. It is a binary classification problem where the target column is Revenue.

## 📊 Dataset
- *12,330* website sessions and *18* columns (17 features + 1 target)
- Features include pages visited, time spent, BounceRates, ExitRates, PageValues, Month, VisitorType, Weekend and SpecialDay
- No missing values, and 125 duplicate rows were removed
- Imbalanced data: only *15.5%* of sessions ended in a purchase

## ⚙️ Workflow
1. *Data understanding:* shape, data types, missing values, duplicates, target distribution
2. *EDA:* distributions, outliers, correlations, purchase rate by month and visitor type
3. *Preprocessing:* one-hot encoding, stratified 70/30 split, StandardScaler, class weights
4. *Baseline:* dummy classifier for comparison
5. *Modelling:* Logistic Regression, Decision Tree, Random Forest, KNN, SVM, Gradient Boosting, XGBoost
6. *Tuning:* GridSearchCV and RandomizedSearchCV with stratified 5-fold cross-validation (F1 scoring)
7. *Evaluation:* Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrices, ROC and PR curves
8. *Interpretation:* feature importance, permutation importance, logistic regression coefficients, error analysis

## 🏆 Key Results
- Tree-based ensemble models performed best: *Gradient Boosting, XGBoost and Random Forest* (ROC-AUC ≈ 0.93, F1 ≈ 0.66)
- Gradient Boosting had the highest F1 and precision. XGBoost had the highest recall, ROC-AUC and PR-AUC
- *PageValues* was the most important feature in all three importance methods
- Without PageValues, XGBoost's ROC-AUC dropped from 0.93 to 0.78

## 🧰 Tech Stack
Python, Jupyter Notebook, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost

## 📁 Repository Structure

├── Untitled1.ipynb        # Full project notebook
├── online_shoppers.csv    # Dataset
└── README.md


## ▶️ How to Run
bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost
jupyter notebook

Open the notebook and run all cells in order.

## ⚠️ Limitations
PageValues is closely linked to the outcome, and the project uses a single dataset and a single train-test split.
