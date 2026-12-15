 MODEL CARD – Customer Churn Prediction

 1. What the model does

This project predicts whether a customer is likely to leave Malligai Fibernet (MFN). It uses machine learning to identify potential churners so that the company can plan retention calls. Logistic Regression with balanced class weights is selected as the preferred model because identifying more actual churners is important for the business.

 2. Data

The dataset contains 600 cleaned customer records. It was divided into 450 training records and 150 testing records using stratified splitting. Eight features were used: tenure, monthly fee, internet speed, outages, support calls, late payments, plan and payment mode. Missing numeric values were handled using median imputation inside the training pipeline. Customer ID, area and area type were excluded from model features. The final bill column was excluded from the normal model because it may cause data leakage.

 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Logistic Balanced | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |

The balanced Logistic Regression model is preferred because it identifies 24 out of 40 actual churners. Its five-fold cross-validation F1-score is 0.527 ± 0.055.

 4. Fairness check

The model was evaluated separately for Rural and Urban customers. Rural recall was 0.500, while Urban recall was 0.682. The actual churn rates were similar in both groups. MFN should investigate this difference and monitor performance across groups.

5. Limitations and safe use

The model is trained on a limited dataset and may not perform equally well for every customer group. Its predictions are not guaranteed to be correct. It should only support customer retention planning and should not automatically deny services, change prices or make other important decisions about customers. Human review is necessary before taking action. The model should be tested and monitored using new customer data before real-world deployment.