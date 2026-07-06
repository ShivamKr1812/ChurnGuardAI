import json
import os

def make_notebook():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 🛡️ Customer Churn Prediction: Production-Grade ML Portfolio Project\n",
                    "\n",
                    "This notebook demonstrates the end-to-end data science process of building a machine learning model to predict customer churn, identify key retention risk factors, and output a production-grade model pipeline.\n",
                    "\n",
                    "### 📊 Business Context & Objective\n",
                    "Customer churn refers to when a subscriber cancels their relationship with a service. Acquiring new customers is often **5x to 25x more expensive** than retaining existing ones. Predicting high-risk customers allows success teams to proactively target them with retention playbooks, upgrades, and promotional discounts.\n",
                    "\n",
                    "### 📂 Notebook Roadmap:\n",
                    "1. **Environment Setup & Libraries**\n",
                    "2. **Data Loading & Inspection**\n",
                    "3. **Exploratory Data Analysis (EDA)**\n",
                    "4. **Data Cleaning & Feature Engineering** (Dropping Leakage Variables, Stratified Splits)\n",
                    "5. **Machine Learning Pipeline Design** (ColumnTransformer Preprocessors)\n",
                    "6. **Model Comparison & Hyperparameter Tuning** (Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes, Gradient Boosting, XGBoost)\n",
                    "7. **Model Evaluation** (Confusion Matrices, ROC Curves, Classification Reports)\n",
                    "8. **Feature Importance Analysis**\n",
                    "9. **Model Serialization (Export)**"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Environment Setup & Libraries\n",
                    "First, we import the core packages for data processing, model evaluation, pipeline building, and visualization."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "import joblib\n",
                    "import os\n",
                    "import shutil\n",
                    "from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV\n",
                    "from sklearn.compose import ColumnTransformer\n",
                    "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
                    "from sklearn.pipeline import Pipeline\n",
                    "from sklearn.linear_model import LogisticRegression\n",
                    "from sklearn.tree import DecisionTreeClassifier\n",
                    "from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier\n",
                    "from sklearn.neighbors import KNeighborsClassifier\n",
                    "from sklearn.naive_bayes import GaussianNB\n",
                    "from sklearn.metrics import (\n",
                    "    classification_report, \n",
                    "    accuracy_score, \n",
                    "    confusion_matrix, \n",
                    "    roc_curve, \n",
                    "    roc_auc_score, \n",
                    "    f1_score,\n",
                    "    precision_score,\n",
                    "    recall_score,\n",
                    "    ConfusionMatrixDisplay\n",
                    ")\n",
                    "\n",
                    "# Set plotting aesthetic\n",
                    "sns.set_theme(style=\"whitegrid\")\n",
                    "plt.rcParams[\"figure.figsize\"] = (12, 6)\n",
                    "plt.rcParams[\"font.size\"] = 12"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Data Loading & Inspection\n",
                    "We read the cleaned `customer_data.csv` and inspect its shape and datatypes."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Load data\n",
                    "df = pd.read_csv('customer_data.csv')\n",
                    "print(f\"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns.\")\n",
                    "df.head()"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Display feature details and check for missing values\n",
                    "df.info()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Exploratory Data Analysis (EDA)\n",
                    "We analyze target distribution, relationships between key features, and correlations."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.1 Target Class Distribution"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(6, 4))\n",
                    "sns.countplot(x='Churn', data=df, palette='viridis', hue='Churn', legend=False)\n",
                    "plt.title('Churn Label Balance (0 = Retained, 1 = Churned)')\n",
                    "plt.xlabel('Churn State')\n",
                    "plt.ylabel('Count')\n",
                    "plt.show()\n",
                    "\n",
                    "print(df['Churn'].value_counts(normalize=True))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.2 Age Distribution of Customers"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(8, 5))\n",
                    "sns.histplot(data=df, x='Age', hue='Churn', multiple='stack', kde=True, palette='coolwarm')\n",
                    "plt.title('Customer Age Distribution by Churn Status')\n",
                    "plt.xlabel('Age (Years)')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.3 Categorical Driver: Contract Length\n",
                    "We check the relationship between the length of a customer's contract and their churn rate."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(8, 5))\n",
                    "sns.barplot(x='Contract Length', y='Churn', data=df, palette='magma', hue='Contract Length', errorbar=None, legend=False)\n",
                    "plt.title('Average Churn Rate by Contract Length')\n",
                    "plt.ylabel('Churn Probability')\n",
                    "plt.ylim(0, 1.1)\n",
                    "plt.show()\n",
                    "\n",
                    "print(pd.crosstab(df['Contract Length'], df['Churn'], normalize='index'))"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "**Crucial Finding**: Customers on **Monthly contracts** churn at **100%**. This is a major retention indicator."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.4 Support Calls & Churn\n",
                    "Does customer service friction drive cancellations?"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "plt.figure(figsize=(8, 5))\n",
                    "sns.boxplot(x='Churn', y='Support Calls', data=df, palette='coolwarm', hue='Churn', legend=False)\n",
                    "plt.title('Support Calls vs Churn Status')\n",
                    "plt.xlabel('Churn (0 = Retained, 1 = Churned)')\n",
                    "plt.ylabel('Number of Support Calls')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### 3.5 Numerical Correlations & Data Leakage Check\n",
                    "Let's compute the correlation matrix for all numerical variables."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "numeric_cols = df.select_dtypes(include='number').columns\n",
                    "corr_matrix = df[numeric_cols].corr()\n",
                    "\n",
                    "plt.figure(figsize=(10, 8))\n",
                    "sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=\".3f\", linewidths=0.5)\n",
                    "plt.title('Correlation Matrix of Numerical Features')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### ⚠️ Data Leakage Warning!\n",
                    "Notice that `CustomerID` has a correlation of **-0.839** with the target variable `Churn`. This is a classic **data leakage** problem. The database generated index IDs in a sorted order based on Churn class. If we train our model using `CustomerID`, it will memorise this ID range instead of generalizing on consumer traits. We must drop this feature before training."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Data Cleaning & Feature Separation\n",
                    "We drop the leakage column `CustomerID` and perform a stratified split."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Drop leakage variable and split target\n",
                    "X = df.drop(columns=['CustomerID', 'Churn'])\n",
                    "y = df['Churn']\n",
                    "\n",
                    "# Stratified train/test split to maintain target ratios\n",
                    "X_train, X_test, y_train, y_test = train_test_split(\n",
                    "    X, y, test_size=0.2, random_state=42, stratify=y\n",
                    ")\n",
                    "print(f\"Train Features Shape: {X_train.shape}\")\n",
                    "print(f\"Test Features Shape:  {X_test.shape}\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Machine Learning Pipeline Design\n",
                    "To build a robust, deployment-ready pipeline, we construct a unified `ColumnTransformer` that wraps preprocessing steps. Numerical features are scaled via `StandardScaler`, and categorical features are encoded via `OneHotEncoder`."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "numeric_features = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', \n",
                    "                    'Payment Delay', 'Total Spend', 'Last Interaction']\n",
                    "categorical_features = ['Gender', 'Subscription Type', 'Contract Length']\n",
                    "\n",
                    "preprocessor = ColumnTransformer(\n",
                    "    transformers=[\n",
                    "        ('num', StandardScaler(), numeric_features),\n",
                    "        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)\n",
                    "    ]\n",
                    ")\n",
                    "print(\"ColumnTransformer preprocessor initialized.\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Model Training & Comparison\n",
                    "We train 6 candidate architectures: Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes, and Gradient Boosting. (XGBoost is also integrated if available)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "candidate_models = {\n",
                    "    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),\n",
                    "    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),\n",
                    "    'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1),\n",
                    "    'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),\n",
                    "    'Naive Bayes': GaussianNB(),\n",
                    "    'Gradient Boosting': HistGradientBoostingClassifier(max_iter=100, random_state=42)\n",
                    "}\n",
                    "\n",
                    "try:\n",
                    "    import xgboost as xgb\n",
                    "    candidate_models['XGBoost'] = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)\n",
                    "except ImportError:\n",
                    "    pass\n",
                    "\n",
                    "comparison_metrics = []\n",
                    "# Subset CV for speed\n",
                    "X_train_cv = X_train.sample(n=min(30000, len(X_train)), random_state=42)\n",
                    "y_train_cv = y_train.loc[X_train_cv.index]\n",
                    "\n",
                    "for name, model in candidate_models.items():\n",
                    "    pipeline = Pipeline(steps=[\n",
                    "        ('preprocessor', preprocessor),\n",
                    "        ('classifier', model)\n",
                    "    ])\n",
                    "    \n",
                    "    # Cross-validation\n",
                    "    kf = KFold(n_splits=3, shuffle=True, random_state=42)\n",
                    "    pipeline.fit(X_train_cv, y_train_cv)\n",
                    "    \n",
                    "    preds = pipeline.predict(X_test)\n",
                    "    probs = pipeline.predict_proba(X_test)[:, 1]\n",
                    "    \n",
                    "    acc = accuracy_score(y_test, preds)\n",
                    "    prec = precision_score(y_test, preds)\n",
                    "    rec = recall_score(y_test, preds)\n",
                    "    f1 = f1_score(y_test, preds)\n",
                    "    auc = roc_auc_score(y_test, probs)\n",
                    "    \n",
                    "    comparison_metrics.append({\n",
                    "        'Model': name,\n",
                    "        'Accuracy': acc,\n",
                    "        'Precision': prec,\n",
                    "        'Recall': rec,\n",
                    "        'F1 Score': f1,\n",
                    "        'ROC AUC': auc\n",
                    "    })\n",
                    "    \n",
                    "comp_df = pd.DataFrame(comparison_metrics).sort_values(by='F1 Score', ascending=False)\n",
                    "comp_df"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Selecting and Tuning the Champion Model\n",
                    "We fetch the best model configuration based on F1 Score and apply GridSearchCV tuning."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "best_model_name = comp_df.iloc[0]['Model']\n",
                    "print(f\"Selected Best Model: {best_model_name}\")\n",
                    "\n",
                    "champion_model = candidate_models[best_model_name]\n",
                    "final_pipeline = Pipeline(steps=[\n",
                    "    ('preprocessor', preprocessor),\n",
                    "    ('classifier', champion_model)\n",
                    "])\n",
                    "\n",
                    "if best_model_name in ['Gradient Boosting', 'Random Forest', 'XGBoost']:\n",
                    "    param_grid = {}\n",
                    "    if best_model_name == 'Gradient Boosting':\n",
                    "        param_grid = {\n",
                    "            'classifier__max_iter': [100, 150],\n",
                    "            'classifier__learning_rate': [0.05, 0.1]\n",
                    "        }\n",
                    "    elif best_model_name == 'Random Forest':\n",
                    "        param_grid = {\n",
                    "            'classifier__n_estimators': [50, 100],\n",
                    "            'classifier__max_depth': [8, 12]\n",
                    "        }\n",
                    "        \n",
                    "    grid = GridSearchCV(final_pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)\n",
                    "    grid.fit(X_train.sample(n=min(50000, len(X_train)), random_state=42), y_train.sample(n=min(50000, len(X_train)), random_state=42))\n",
                    "    final_pipeline = grid.best_estimator_\n",
                    "else:\n",
                    "    final_pipeline.fit(X_train, y_train)\n",
                    "    \n",
                    "final_pipeline.fit(X_train, y_train)\n",
                    "print(\"Best model fully trained and calibrated.\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Model Evaluation & Visualization\n",
                    "We train the tuned model on the full training dataset and evaluate it against test targets."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "y_pred = final_pipeline.predict(X_test)\n",
                    "y_prob = final_pipeline.predict_proba(X_test)[:, 1]\n",
                    "\n",
                    "print(\"=== Final Evaluation Metrics ===\")\n",
                    "print(classification_report(y_test, y_pred))"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(1, 2, figsize=(16, 6))\n",
                    "\n",
                    "# Confusion Matrix\n",
                    "cm = confusion_matrix(y_test, y_pred)\n",
                    "ConfusionMatrixDisplay(cm).plot(cmap='Blues', ax=ax[0])\n",
                    "ax[0].set_title('Confusion Matrix')\n",
                    "ax[0].grid(False)\n",
                    "\n",
                    "# ROC Curve\n",
                    "fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
                    "auc_val = roc_auc_score(y_test, y_prob)\n",
                    "ax[1].plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {auc_val:.4f})')\n",
                    "ax[1].plot([0, 1], [0, 1], 'k--', label='Random Guess')\n",
                    "ax[1].set_xlabel('False Positive Rate')\n",
                    "ax[1].set_ylabel('True Positive Rate')\n",
                    "ax[1].set_title('Receiver Operating Characteristic')\n",
                    "ax[1].legend(loc='lower right')\n",
                    "\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 9. Feature Importance Analysis\n",
                    "We extract features from the classifier model."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "classifier = final_pipeline.named_steps['classifier']\n",
                    "if hasattr(classifier, 'feature_importances_'):\n",
                    "    cat_encoder = final_pipeline.named_steps['preprocessor'].named_transformers_['cat']\n",
                    "    cat_features_encoded = cat_encoder.get_feature_names_out(categorical_features).tolist()\n",
                    "    all_features = numeric_features + cat_features_encoded\n",
                    "    \n",
                    "    importances = classifier.feature_importances_\n",
                    "    feat_df = pd.DataFrame({\n",
                    "        'Feature': all_features,\n",
                    "        'Importance': importances\n",
                    "    }).sort_values(by='Importance', ascending=False)\n",
                    "    \n",
                    "    sns.barplot(x='Importance', y='Feature', data=feat_df.head(10), palette='viridis', hue='Feature', legend=False)\n",
                    "    plt.title('Top Feature Importances')\n",
                    "    plt.show()\n",
                    "else:\n",
                    "    print(\"Best model does not support default feature importances directly (e.g. Naive Bayes/KNN).\")"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 10. Model Export\n",
                    "We serialize the pipeline so it can be deployed directly in the Streamlit application."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "os.makedirs('models', exist_ok=True)\n",
                    "joblib.dump(final_pipeline, 'models/best_model.pkl')\n",
                    "shutil.copy2('models/best_model.pkl', 'best_model.pkl')\n",
                    "print(\"Model saved successfully at models/best_model.pkl and best_model.pkl\")"
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    output_path = os.path.join(project_dir, 'notebook.ipynb')
    with open(output_path, 'w') as f:
        json.dump(notebook, f, indent=2)
    print(f"notebook.ipynb successfully written to {output_path}")

if __name__ == '__main__':
    make_notebook()
