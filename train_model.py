import os
import pandas as pd
import numpy as np
import joblib
import shutil
from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report

def main():
    print("==================================================")
    # 1. Setup workspace paths
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_dir, 'customer_data.csv')
    model_save_dir = os.path.join(project_dir, 'models')
    os.makedirs(model_save_dir, exist_ok=True)
    
    print(f"Project Root Directory: {project_dir}")
    print(f"Loading data from: {data_path}")
    
    # Load dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing customer_data.csv at {data_path}!")
        
    df = pd.read_csv(data_path)
    print(f"Dataset successfully loaded. Shape: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 2. Separate predictors and target (drop leakage column CustomerID)
    X = df.drop(columns=['CustomerID', 'Churn'])
    y = df['Churn']
    
    # 3. Stratified Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]} samples, Test size: {X_test.shape[0]} samples.")
    
    # 4. Feature Preprocessing Pipeline
    numeric_features = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 
                        'Payment Delay', 'Total Spend', 'Last Interaction']
    categorical_features = ['Gender', 'Subscription Type', 'Contract Length']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # 5. Define ML Models Dictionary
    # We include Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes, and Gradient Boosting
    candidate_models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1),
        'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        'Naive Bayes': GaussianNB(),
        'Gradient Boosting': HistGradientBoostingClassifier(max_iter=100, random_state=42)
    }
    
    # Try importing XGBoost dynamically
    try:
        import xgboost as xgb
        candidate_models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1
        )
        print("XGBoost is available and added to the training queue.")
    except ImportError:
        print("XGBoost is not installed or available. Skipping XGBoost.")

    # 6. Evaluate all baseline models using Cross Validation
    print("\n--- Running Baseline Cross-Validation Evaluations ---")
    comparison_metrics = []
    
    # To keep cross-validation fast, we sample a subset of 30k rows for initial evaluation
    sample_size = min(30000, len(X_train))
    sample_idx = np.random.choice(X_train.index, size=sample_size, replace=False)
    X_train_cv = X_train.loc[sample_idx]
    y_train_cv = y_train.loc[sample_idx]
    
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    
    for name, model in candidate_models.items():
        print(f"Evaluating {name}...")
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        cv_results = cross_validate(
            pipeline, X_train_cv, y_train_cv, cv=kf, 
            scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        )
        
        comparison_metrics.append({
            'Model': name,
            'Accuracy': np.mean(cv_results['test_accuracy']),
            'Precision': np.mean(cv_results['test_precision']),
            'Recall': np.mean(cv_results['test_recall']),
            'F1 Score': np.mean(cv_results['test_f1']),
            'ROC AUC': np.mean(cv_results['test_roc_auc'])
        })
        
    comp_df = pd.DataFrame(comparison_metrics).sort_values(by='F1 Score', ascending=False)
    print("\nModel Comparison Table:")
    print(comp_df.to_string(index=False))
    
    # 7. Select Champion Model based on F1 Score and ROC AUC
    best_row = comp_df.iloc[0]
    best_model_name = best_row['Model']
    print(f"\nChampion Model Selected: {best_model_name} (F1: {best_row['F1 Score']:.4f}, AUC: {best_row['ROC AUC']:.4f})")
    
    # 8. Train the final Champion Model on Full Train set & Tune hyperparameters if necessary
    champion_classifier = candidate_models[best_model_name]
    final_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', champion_classifier)
    ])
    
    # Execute fine-tuning if it is Gradient Boosting or Random Forest or XGBoost
    if best_model_name in ['Gradient Boosting', 'Random Forest', 'XGBoost']:
        print(f"\n--- Tuning Hyperparameters for {best_model_name} ---")
        
        param_grid = {}
        if best_model_name == 'Gradient Boosting':
            param_grid = {
                'classifier__max_iter': [100, 150],
                'classifier__learning_rate': [0.05, 0.1]
            }
        elif best_model_name == 'Random Forest':
            param_grid = {
                'classifier__n_estimators': [50, 100],
                'classifier__max_depth': [8, 12]
            }
        elif best_model_name == 'XGBoost':
            param_grid = {
                'classifier__n_estimators': [100, 150],
                'classifier__max_depth': [5, 7]
            }
            
        # Sample 50k rows for GridSearch tuning
        grid_sample = min(50000, len(X_train))
        grid_idx = np.random.choice(X_train.index, size=grid_sample, replace=False)
        X_train_grid = X_train.loc[grid_idx]
        y_train_grid = y_train.loc[grid_idx]
        
        grid = GridSearchCV(final_pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)
        grid.fit(X_train_grid, y_train_grid)
        
        print(f"Optimal Parameters: {grid.best_params_}")
        final_pipeline = grid.best_estimator_
        
    print(f"\nTraining best model on full training set ({len(X_train)} samples)...")
    final_pipeline.fit(X_train, y_train)
    
    # Evaluate final model on Test Set
    y_pred = final_pipeline.predict(X_test)
    y_prob = final_pipeline.predict_proba(X_test)[:, 1]
    
    test_acc = accuracy_score(y_test, y_pred)
    test_prec = precision_score(y_test, y_pred)
    test_rec = recall_score(y_test, y_pred)
    test_f1 = f1_score(y_test, y_pred)
    test_auc = roc_auc_score(y_test, y_prob)
    
    print("\n--- Final Test Set Performance ---")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Precision: {test_prec:.4f}")
    print(f"Recall:    {test_rec:.4f}")
    print(f"F1 Score:  {test_f1:.4f}")
    print(f"ROC AUC:   {test_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # 9. Save pipeline to target destinations
    model_name = "best_model.pkl"
    local_save_path = os.path.join(model_save_dir, model_name) # models/best_model.pkl
    root_save_path = os.path.join(project_dir, model_name)    # best_model.pkl
    
    print(f"\nSaving model to: {local_save_path}")
    joblib.dump(final_pipeline, local_save_path)
    
    print(f"Copying model to: {root_save_path}")
    shutil.copy2(local_save_path, root_save_path)
    
    print("==================================================")
    print("Model Training and Serialization completed successfully!")

if __name__ == '__main__':
    main()
