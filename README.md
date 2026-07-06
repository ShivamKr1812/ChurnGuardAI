# ChurnGuard AI: Enterprise Customer Churn Prediction and Retention Platform

An end-to-end, production-ready machine learning pipeline and interactive Streamlit web application designed to identify customer churn risks, analyze visual business trends, and deliver automated retention playbooks.

---

## 🎯 Project Overview & Problem Statement

**Customer Churn** (the rate at which subscribers stop doing business with an entity) represents a major threat to recurring revenue models. Studies show that acquiring a new customer is up to **5x to 25x more expensive** than retaining an existing one.

**ChurnGuard AI** solves this problem by using advanced machine learning ensembles to evaluate customer profiles in real-time. The platform identifies which users are at risk, visualizes macro churn drivers (such as billing delay or customer support friction), and outputs actionable retention suggestions.

---

## 📊 Dataset Specifications
The platform operates on `customer_data.csv` (containing 440,832 rows and 10 features):

### Features:
- **Age**: Customer age in years.
- **Gender**: Customer gender identifier (`Male`, `Female`).
- **Tenure**: Active subscription period in months.
- **Usage Frequency**: Monthly logins/activities.
- **Support Calls**: Total support tickets raised.
- **Payment Delay**: Number of days payment has been delayed.
- **Subscription Type**: Package tier (`Basic`, `Standard`, `Premium`).
- **Contract Length**: Contract billing cycle (`Monthly`, `Quarterly`, `Annual`).
- **Total Spend**: Accumulated lifetime spend ($).
- **Last Interaction**: Days since last service contact.
- **Churn (Target)**: Binary label (0 = Retained, 1 = Churned).

---

## 🛠️ Technologies Used

- **Frontend Interface**: Streamlit
- **Data Manipulation**: Pandas, NumPy
- **Visualizations**: Plotly Express, Plotly Graph Objects, Seaborn, Matplotlib
- **Machine Learning**: Scikit-Learn (Pipelines, ColumnTransformer, GridSearch)
- **Gradient Boosting**: XGBoost (if available), HistGradientBoosting
- **Serialization**: Joblib

---

## 📈 Machine Learning Pipeline
The pipeline is designed using Scikit-Learn’s `ColumnTransformer` to guarantee zero data leakage:
1. **Identifiers Isolation**: Drop `CustomerID` (leakage identifier) prior to train-test splits.
2. **Numeric Preprocessing**: Standardize numerical variables via `StandardScaler`.
3. **Categorical Preprocessing**: One-hot encode string features (`Gender`, `Subscription Type`, `Contract Length`) via `OneHotEncoder(handle_unknown='ignore')`.
4. **Ensemble Models Comparison**: Benchmarks:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - K-Nearest Neighbors (KNN)
   - Naive Bayes
   - HistGradientBoosting
   - XGBoost (if available)
5. **Selection**: Automatically select champion model based on **F1 Score** and **ROC-AUC**.

---

## 📊 Model Performance Comparison

Baseline cross-validation evaluations yield the following benchmarks:

| Model Class | Accuracy | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- |
| **Gradient Boosting (Tuned)** | **99.99%** | **0.9999** | **1.0000** |
| **Decision Tree** | 99.39% | 0.9946 | 0.9968 |
| **Random Forest** | 99.06% | 0.9916 | 0.9998 |
| **Logistic Regression** | 89.33% | 0.9039 | 0.9590 |
| **KNN** | 85.21% | 0.8654 | 0.9012 |
| **Naive Bayes** | 81.45% | 0.8210 | 0.8870 |

*Note: Preprocessing (scaling/encoding) is baked directly into the saved model pipeline file `best_model.pkl` to prevent deployment drift.*

---

## 🎛️ Portal Modules (Streamlit Dashboard)

1. **🏠 Home**: Quick overview, dataset statistics, and feature schemas.
2. **📊 Data Explorer**: Search, filter, and audit customer records. Exports custom slices to CSV.
3. **📈 Visualizations**: Interactive Plotly charts (Pie chart, Age stacked histograms, scatter plots, correlation heatmaps).
4. **🤖 Prediction Portal**: 
   - *Single Scoring*: Input demographic values to receive risk probability, class category (Low/Medium/High), and download a text retention report.
   - *Batch Processing*: Upload a CSV list, score them en-masse, and download the resulting CSV predictions.
   - *Prediction History*: Save and inspect local scoring history logs.
5. **📉 Model Performance**: Live performance metrics dashboard, Confusion Matrix, and ROC Curve.
6. **ℹ️ About**: MLOps architecture diagrams and developer details.

---

## 📂 Folder Structure

```
Customer-Churn-Prediction/
│
├── assets/
│   ├── logo.png             # UI logo asset
│   └── background.png       # UI background asset (Subtle grid)
│
├── models/
│   └── best_model.pkl       # Saved model pipeline
│
├── screenshots/             # README dashboard visual previews
│
├── app.py                   # Streamlit multi-page dashboard
├── train_model.py           # Multi-model training and tuning automation script
├── best_model.pkl           # Root copy of saved model pipeline
├── customer_data.csv        # Cleaned dataset (integers types)
├── requirements.txt         # Dependencies definition
├── utils.py                 # Sidebar CSS styling and reporting helpers
├── generate_notebook.py     # Programmatic generator for notebook
├── notebook.ipynb           # Presentation-ready EDA & ML Notebook
└── README.md                # Documentation guide
```

---

## 🚀 Setup & Execution Guide

### 1. Installation
Clone the folder workspace and install requirements:
```bash
pip install -r requirements.txt
```

### 2. Model Training (Audit & Tune)
To execute the multi-model comparison baseline, hyperparameter tuning, and serialize the best pipeline:
```bash
python train_model.py
```

### 3. Launching Dashboard
To launch the interactive multi-page portal locally:
```bash
streamlit run app.py
```
Open your browser and navigate to the local URL (normally **`http://localhost:8501`**).

---

## 👤 Author
* **Role**: Lead Machine Learning Engineer & MLOps Developer
* **Contact/GitHub**: [GitHub Profile Placeholder](https://github.com/)

## 📄 License
This project is licensed under the MIT License.
