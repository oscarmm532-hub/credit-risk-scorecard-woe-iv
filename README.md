# Regulatory Credit Risk Scorecard (WoE, IV & KS Evaluation)

An auditable, Basel-aligned credit risk scoring pipeline built with **Python**, **Scikit-Learn**, and **Matplotlib** that transforms financial predictors via **Weight of Evidence (WoE)**, ranks predictive power using **Information Value (IV)**, calibrates a **Logistic Regression** probability-of-default (PD) model, scales scores to a **300–850 PDO scorecard**, and evaluates separation via the **Kolmogorov-Smirnov (KS) Statistic** and **Gini Coefficient**.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Applicant Bureau Data<br/>12k Loans • DTI • Utilization] --> B[Quantile Binning & WoE<br/>Laplace-Smoothed Log-Odds]
    B --> C[Information Value Ranking<br/>Feature Predictive Power]
    C --> D[Calibrated Logistic Regression<br/>PDO Score Scaling 300–850]
    D --> E[Regulatory Validation<br/>KS Statistic • Gini • ROC-AUC]
```

## Scorecard Diagnostic Report
![Credit Risk Scorecard Report](credit_scorecard_report.png)

## Project Structure
* `src/credit_scorecard.py` — Simulates applicant credit bureau records, computes quantile-binned Weight of Evidence (WoE) and Information Value (IV) without data leakage, fits a Logistic Regression PD model, scales log-odds into a 300–850 scorecard, and generates `credit_scorecard_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Leakage-Free WoE Transformation:** Bin boundaries and WoE mappings are fitted exclusively on the stratified training split (`70%`) with Laplace smoothing before transforming the holdout test set (`30%`).
* **Points to Double the Odds (PDO) Scaling:** Converts continuous default probabilities into standardized bank credit scores ($300\text{–}850$) anchored at a base score of $600$ ($19:1$ good-to-bad odds) and $\text{PDO} = 40$.
* **Regulatory Discriminatory Metrics:** Evaluates separation between good payers and defaulted accounts using the **KS Statistic** (maximum cumulative distribution divergence), **Gini Coefficient**, and **ROC-AUC**.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/credit-risk-scorecard-woe-iv.git](https://github.com/oscarmm532-hub/credit-risk-scorecard-woe-iv.git)
cd credit-risk-scorecard-woe-iv
pip install -r requirements.txt
python src/credit_scorecard.py
```

<img width="524" height="162" alt="image" src="https://github.com/user-attachments/assets/5ba27c57-adcd-4e3a-8a65-f223202f3b85" />

