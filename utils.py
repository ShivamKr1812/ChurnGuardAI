import streamlit as st
import pandas as pd
import base64
import json
import os
from datetime import datetime

# Define location for local history storage
HISTORY_FILE = "prediction_history.json"

def load_custom_css():
    """Injects premium dark-themed custom CSS styling into the Streamlit app."""
    css_content = """
    <style>
        /* General layout settings */
        .main {
            background-color: #0f111a;
            color: #e2e8f0;
            font-family: 'Inter', 'Outfit', sans-serif;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #141724 !important;
            border-right: 1px solid #23283d;
        }
        
        /* Premium custom headers */
        h1, h2, h3, h4 {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        
        .dashboard-title {
            background: linear-gradient(135deg, #a855f7, #3b82f6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.75rem;
            font-weight: 800;
            margin-bottom: 0.25rem;
        }
        
        .dashboard-subtitle {
            color: #94a3b8;
            font-size: 1.1rem;
            margin-bottom: 2rem;
        }
        
        /* Custom Cards */
        .premium-card {
            background-color: #181c2e;
            border: 1px solid #252a42;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 1.25rem;
            transition: all 0.25s ease;
        }
        
        .premium-card:hover {
            border-color: #3b82f6;
            transform: translateY(-2px);
            box-shadow: 0 8px 30px rgba(59, 130, 246, 0.1);
        }
        
        /* Status cards */
        .status-card {
            border-left: 5px solid;
            border-radius: 8px;
            padding: 16px 20px;
            margin: 15px 0;
            background-color: #1a2035;
        }
        
        .status-stay {
            border-left-color: #10b981;
            background: linear-gradient(135deg, #132a26, #161f30);
            border: 1px solid #10b981;
        }
        
        .status-churn {
            border-left-color: #ef4444;
            background: linear-gradient(135deg, #3b181a, #1a1622);
            border: 1px solid #ef4444;
        }
        
        /* Custom buttons */
        .stButton>button {
            background: linear-gradient(135deg, #a855f7, #3b82f6);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.6rem 1.8rem;
            font-weight: 600;
            transition: all 0.2s ease;
        }
        
        .stButton>button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 15px rgba(168, 85, 247, 0.4);
            color: white;
        }
        
        /* Badge pill */
        .badge-pill {
            display: inline-block;
            padding: 0.35em 0.85em;
            font-size: 0.85em;
            font-weight: 600;
            line-height: 1;
            text-align: center;
            white-space: nowrap;
            vertical-align: baseline;
            border-radius: 50px;
        }
        
        .badge-danger {
            background-color: rgba(239, 68, 68, 0.2);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        
        .badge-success {
            background-color: rgba(16, 185, 129, 0.2);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        
        /* Footer */
        .premium-footer {
            text-align: center;
            color: #64748b;
            font-size: 0.85rem;
            margin-top: 4rem;
            border-top: 1px solid #1e293b;
            padding-top: 1.5rem;
        }
    </style>
    """
    st.markdown(css_content, unsafe_allow_html=True)

def save_prediction(input_data, prediction, probability, risk_level):
    """Saves a prediction entry to local storage for prediction history."""
    record = input_data.copy()
    record['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record['Prediction'] = "Churn" if prediction == 1 else "Retained"
    record['Probability'] = float(probability)
    record['Risk_Level'] = risk_level
    
    history = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r') as f:
                history = json.load(f)
        except Exception:
            history = []
            
    history.append(record)
    
    # Keep only the last 50 predictions
    if len(history) > 50:
        history = history[-50:]
        
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=4)

def load_prediction_history():
    """Loads prediction history records from local storage."""
    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame()
    try:
        with open(HISTORY_FILE, 'r') as f:
            data = json.load(f)
        return pd.DataFrame(data)
    except Exception:
        return pd.DataFrame()

def clear_prediction_history():
    """Deletes all local prediction history records."""
    if os.path.exists(HISTORY_FILE):
        try:
            os.remove(HISTORY_FILE)
            return True
        except Exception:
            return False
    return False

def generate_prediction_report(input_dict, prediction, probability, risk_level):
    """Generates a downloadable text prediction report string."""
    status = "CHURN RISK" if prediction == 1 else "RETAINED"
    
    report = f"""==================================================
        CHURNGUARD AI - CUSTOMER RETENTION REPORT
==================================================
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Customer Churn Prediction Status: {status}
Churn Risk Probability: {probability * 100:.2f}%
Risk Categorization: {risk_level}

--- Customer Profile Details ---
"""
    for key, val in input_dict.items():
        report += f"{key:<25}: {val}\n"
        
    report += """
==================================================
Retention Policy Recommendation:
"""
    if prediction == 1:
        report += "WARNING: High Churn Likelihood. Immediate intervention recommended.\n"
        if input_dict.get('Contract Length') == 'Monthly':
            report += "- Action: Target customer with contract conversion campaign (Monthly -> Annual upgrade offer).\n"
        if input_dict.get('Support Calls', 0) > 3:
            report += "- Action: Initiate customer service quality outreach to address unresolved issues.\n"
        report += "- Action: Offer active promotional discounts or value-add loyalty features.\n"
    else:
        report += "INFO: Low Churn Likelihood. Maintain standard relations.\n"
        report += "- Action: Enroll customer in automated NPS (Net Promoter Score) loyalty survey.\n"
        
    report += "==================================================\n"
    return report

def get_table_download_link(df, filename="predictions.csv", label="📥 Download Predictions CSV"):
    """Generates a link to download a Pandas dataframe as a CSV file."""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}" class="badge-pill badge-success" style="text-decoration:none; color:white; display:inline-block; padding: 8px 16px; font-weight:600; background-color:#10b981; border-radius:8px;">{label}</a>'
    return href
