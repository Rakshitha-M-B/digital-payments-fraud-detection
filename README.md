# Fraud Detection System for a Digital Payments Platform

An end-to-end machine learning pipeline built to detect rare fraudulent transactions (~1.66% fraud rate) on a simulated digital payments dataset (`transactions_project.csv`). The system focuses on leakage-free preprocessing, ensemble comparison via PR-AUC, cost-based threshold optimization, and real-time transaction risk scoring.

## Project Overview

- **Data Cleaning:** Cleaned 20,060 raw records down to 19,986 valid transactions (331 frauds, 1.66% fraud rate) by removing 60 duplicates, standardizing 32 inconsistent merchant category labels into 8 categories, dropping 14 impossible rows, and median-imputing missing values in `account_age_days`, `distance_from_home_km`, and `ip_risk_score`.
- **Feature Engineering:** Created `amount_ratio` (`amount_usd / avg_amount_30d`) to capture unusual spending relative to each account's 30-day average.
- **Leakage Prevention:** Wrapped `StandardScaler` and `OneHotEncoder` inside a scikit-learn `ColumnTransformer` and `Pipeline`, strictly performing a 75/25 stratified train-test split (14,989 train / 4,997 test) before any oversampling or cross-validation.
- **Cost-Sensitive Thresholding:** Selected the optimal flagging threshold using 5-fold out-of-fold training probabilities based on business error costs ($200 per missed fraud vs. $5 per manual review).

## Model Comparison & Results

| Model | Test Accuracy | Test Precision | Test Recall | Test PR-AUC | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Plain) | 0.9844 | 0.667 | 0.120 | 0.277 | 0.886 |
| Logistic Regression (Balanced) | 0.8469 | 0.081 | 0.795 | 0.184 | 0.888 |
| Logistic Regression (Oversampled) | 0.8475 | 0.080 | 0.783 | 0.186 | 0.887 |
| Random Forest (Default) | 0.9456 | 0.171 | 0.590 | 0.468 | 0.900 |
| Gradient Boosting | 0.9876 | 0.714 | 0.422 | 0.433 | 0.885 |
| **Tuned Random Forest** | **0.9816** | **0.452** | **0.506** | **0.500** | **0.891** |
| Isolation Forest (Unsupervised) | — | — | — | 0.066 | 0.784 |

- **Best Cross-Validated Model:** Random Forest achieved the highest 5-fold stratified CV PR-AUC (0.449 ± 0.044) compared to Gradient Boosting (0.435 ± 0.064) and Balanced Logistic Regression (0.264 ± 0.058).
- **Hyperparameter Tuning:** `GridSearchCV` selected `max_depth=14` and `min_samples_leaf=10`, improving CV PR-AUC to **0.508**.

## Cost-Based Threshold & Action System

- **Threshold Optimization:** Lowering the decision threshold from `0.50` to **`0.16`** increased test-set recall from **50.6%** to **75.9%** (reducing missed frauds from 41 to 20) and lowered total business cost from **$8,455** to **$6,970**.
- **Top 3 Risk Drivers:** `amount_ratio` (0.244), `amount_usd` (0.161), and `hour` (0.093).
- **Test Set Decision Breakdown (4,997 transactions, 83 frauds):**
  - **APPROVE** (risk < 16%): 4,340 transactions (20 frauds)
  - **REVIEW** (risk 16% – 59.9%): 600 transactions (27 frauds)
  - **BLOCK** (risk >= 60%): 57 transactions (36 frauds)

## Repository Structure

- `Fraud_detection.ipynb` — Complete notebook containing Tasks 1–5, visualizations, results dictionaries, and written analysis.
- `transactions_project.csv` — Simulated digital payments transaction dataset.
- `requirements.txt` — Python dependencies.
- `README.md` — Project documentation.

## How to Run

1. Clone the repository and navigate into the folder:
   `git clone <your-repo-url> && cd <your-repo-folder>`
2. Install the required packages:
   `pip install -r requirements.txt`
3. Open `Fraud_detection.ipynb` in Google Colab or Jupyter Notebook and run all cells from top to bottom.