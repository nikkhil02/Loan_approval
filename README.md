# Loan Approval Classification Using Machine Learning

Project Overview
This project aims to predict whether a loan application will be approved or rejected based on the applicant's financial information, credit history and other relevant features using supervised machine learning techniques.

Dataset
The dataset contains historical loan application records, including applicant income, co-applicant income, loan amount, credit history, education, employment status and property area.
->Dataset Source:"https://huggingface.co/datasets/S-a-r-a/LoanApprovalPrediction"
->Total Records : 614
-> Total Column: 13
-> Dataset: Loan_Approval.csv
-> Target Variable: Loan_Status
-> Classification Type:Binary Classification

 Machine Learning Algorithms used here
1. Logistic Regression
2. Decision Tree
3. Random Forest

 Project Workflow
1. Dataset Loading and Exploratory Data Analysis (EDA)
2. Feature and Target Variable Separation
3. Dataset Splitting (70% Training, 15% Validation, 15% Testing)
4. Data Preprocessing
5. Model Training and Validation
6. Performance Evaluation and Model Comparison
7. Best Model Selection and Final Testing
8. Fairness Analysis
9. Model Saving and Loan Approval Prediction

 Evaluation Metrics
1.Accuracy
2.Precision
3. Recall
4. F1 Score
5. Confusion Matrix

 Technologies Used
-> Python
-> Pandas
-> NumPy
-> Matplotlib
-> Seaborn
-> Scikit-learn
->Joblib
-> Google Colab

 Key Features
-> Handling missing values and categorical data.
-> Comparison of three classification algorithms.
-> Selection of the best-performing model based on validation accuracy.
-> Gender-wise and marital status-wise fairness analysis.
-> Interactive loan approval prediction using applicant details.

 How to Run
1. Download the notebook and CSV dataset.
2. Open the notebook in Google Colab.
3. Upload Loan_Approval.csv to the Colab runtime.
4. Execute all cells sequentially.
5. Enter the applicant details to obtain the predicted loan approval status.

 Limitations
->The model is trained on a limited historical dataset and may reflect existing biases in loan approval decisions. It is intended for educational purposes and not for actual banking decisions.
