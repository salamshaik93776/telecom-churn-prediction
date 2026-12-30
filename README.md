# Telecom Customer Churn Prediction

## Project Overview

Telecom Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave the company or continue using its services.

The project uses **Logistic Regression** to identify customers who are likely to churn based on their service usage, contract details, billing information and other customer characteristics.

## Live Demo

[Click here to use the Telecom Customer Churn Prediction App](https://telecom-churn-prediction-06.streamlit.app/)

## Problem Statement

Customer churn is a major challenge for telecom companies. Losing customers affects business revenue.

The objective of this project is to predict potential customer churn so that telecom companies can identify customers who may leave and take steps to retain them.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Logistic Regression
- Streamlit
- Joblib
- GitHub

## Dataset

- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Target variable: `Churn`
- Churn = Yes (1)
- Churn = No (0)

## Machine Learning Workflow

1. Data collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature encoding using One-Hot Encoding
5. Train-test split (80:20)
6. Feature scaling using StandardScaler
7. Model training using Logistic Regression
8. Model evaluation
9. Class balancing and threshold tuning
10. Model saving and loading
11. Web application development
12. Deployment using Streamlit Community Cloud

## Model Performance

The weighted Logistic Regression model was evaluated using the test dataset.

| Metric | Churn class |
|---|---:|
| Precision | 50.69% |
| Recall | 78.61% |
| F1-score | 61.64% |

Selected classification threshold: **0.5**

The model achieved approximately 74% overall accuracy with class balancing.

## Application Features

- Customer information input form
- Churn prediction
- Customer stay/churn classification
- No-churn probability
- Churn probability

## How to Run Locally

1. Clone this repository:

```bash
git clone https://github.com/YOUR_USERNAME/telecom-churn-prediction.git
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
streamlit run app.py
```

## Project Files

- `app.py` – Streamlit application and prediction logic.
- `telecom_churn_model.pkl` – Saved machine learning model, scaler and training feature information.
- `requirements.txt` – Required Python libraries.
- `README.md` – Project documentation.

## Conclusion

This project demonstrates how Machine Learning can help telecom companies identify customers who are likely to leave their services.

It combines data analysis, preprocessing, classification, model evaluation and deployment into a complete end-to-end Machine Learning application.

---

**Developed as a Machine Learning project using Python and Logistic Regression.**

## Application Screenshots

![Telecom Churn Prediction App](telecom-churn-prediction-06.streamlit.app_.png)
