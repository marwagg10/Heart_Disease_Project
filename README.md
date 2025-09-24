# Heart Disease Prediction using Machine Learning

This project implements a **comprehensive machine learning pipeline** on the [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+Disease).  
The goal is to assist in **early detection of heart disease** by training ML models and deploying a user-friendly **Streamlit web app** for real-time predictions.

---

## Features

- **Data Preprocessing & Cleaning** (handling missing values, encoding categorical variables, scaling numerical features).  
- **Dimensionality Reduction (PCA)** to retain essential variance.  
- **Feature Selection** using Random Forest importance, Chi-Square Test, RFE.  
- **Supervised Models**: Logistic Regression, Decision Tree, Random Forest, SVM.  
- **Unsupervised Models**: K-Means, Hierarchical Clustering.  
- **Model Evaluation**: Accuracy, Precision, Recall, F1-score, ROC-AUC.  
- **Hyperparameter Tuning** with GridSearchCV and RandomizedSearchCV.  
- **Deployment**: Streamlit UI for real-time predictions + Ngrok for public sharing.  

---

## Best Model

After evaluation, **Random Forest** was selected as the best-performing model with the following metrics:

- **Accuracy:** 98.5%  
- **Precision:** 100%  
- **Recall:** 97%  
- **F1-score:** 98.5%  
- **ROC-AUC:** 0.99  

The final trained model is exported as `final_model.pkl` and integrated into the Streamlit app.

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/heart-disease-prediction.git
   cd heart-disease-prediction
