# Fraud Detection System for a Digital Payments Platform

End-to-end machine learning fraud detection pipeline built in Python and scikit-learn on 20,060 simulated payment transactions.

## Key Results
- **Data Cleaning & Feature Engineering:** Deduplication (`60` duplicates removed), label standardization (`32 -> 8` categories), impossible-row filtering (`14` removed), median imputation, and `amount_ratio` (`amount_usd / avg_amount_30d`) engineering.
- **Imbalance & Leakage Prevention:** Stratified 75/25 split (`14,989` train / `4,997` test), `class_weight="balanced"`, training-only oversampling, and a controlled data-leakage experiment.
- **Model Comparison & Tuning:** Evaluated Logistic Regression, Random Forest, Gradient Boosting, and Isolation Forest with 5-fold Stratified CV and `GridSearchCV` (tuned Random Forest test `PR-AUC = 0.507`, `ROC-AUC = 0.903`).
- **Cost-Sensitive Thresholding & Scoring:** Selected threshold `0.26` via out-of-fold probabilities using asymmetric error costs (`$200` missed fraud vs. `$5` manual review), reducing test cost from `$7,820` to `$6,865`, and implemented `score_transaction(txn)` returning a `0–100` risk score and `APPROVE` / `REVIEW` / `BLOCK` action.

## Project Structure
```text
fraud_project/
├── data/
│   └── transactions_project.csv
├── fraud_detection_project.ipynb
└── README.md
```

## Tech Stack
- Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
