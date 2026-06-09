import streamlit as st
import polars as pl
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os
import sys
import pickle

# Add src directory to path to import pipeline modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from feature_eng import engineer_features
from data_ingestion import normalize_and_clip

st.set_page_config(page_title="Intelligent Network Intrusion Detection", layout="wide")
pd.set_option("styler.render.max_elements", 1000000)

st.title("Intelligent Network Intrusion Detection System")
st.markdown("Upload raw network flow data to detect malicious traffic and analyze zero-day anomalies using XGBoost and SHAP.")

# Load Model
@st.cache_resource
def load_model_and_encoder():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'xgboost_advanced.xgb')
    encoder_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'label_encoder.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        return None, None
        
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    
    with open(encoder_path, 'rb') as f:
        le = pickle.load(f)
        
    return model, le

model, le = load_model_and_encoder()

if model is None or le is None:
    st.error("Model or LabelEncoder not found. Please train the XGBoost model first by running src/supervised.py.")
    st.stop()

uploaded_file = st.file_uploader("Upload Network Traffic CSV", type=["csv"])

if uploaded_file is not None:
    st.write("### Processing Data...")
    
    # Read with Polars
    try:
        df = pl.read_csv(uploaded_file, ignore_errors=True)
        # Clean column names (strip whitespace)
        cleaned_columns = [col.strip() for col in df.columns]
        df = df.rename(dict(zip(df.columns, cleaned_columns)))
        
        # Check required columns
        required_cols = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Fwd Packets Length Total", "Bwd Packets Length Total"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            st.error(f"Missing required columns in CSV: {missing}")
            st.stop()
            
        st.success(f"Successfully loaded {df.height} rows.")
        
        # Pipeline execution
        with st.spinner("Engineering L3/L4 Features & Normalizing..."):
            df_features = engineer_features(df)
            df_normalized = normalize_and_clip(df_features)
        
        # Prediction
        st.write("### Intrusion Detection Results")
        with st.spinner("Running XGBoost Inference..."):
            df_pd = df_normalized.to_pandas()
            if "Label" in df_pd.columns:
                X = df_pd.drop(columns=["Label"])
            else:
                X = df_pd
                
            # XGBoost multi-class returns raw numeric predictions
            pred_numeric = model.predict(X)
            # Probability of the predicted class
            probs = model.predict_proba(X).max(axis=1) 
            
            # Decode numeric predictions back to strings
            pred_labels = le.inverse_transform(pred_numeric)
            
            # Add to dataframe for display
            display_df = X.copy()
            display_df["Prediction"] = ["Normal" if p == "BENIGN" else f"Attack ({p})" for p in pred_labels]
            display_df["Risk / Confidence Score"] = probs
            
            st.dataframe(display_df.style.map(lambda x: "background-color: #ffcccc" if isinstance(x, str) and "Attack" in x else "", subset=["Prediction"]))
            
            malicious_count = sum(p != "BENIGN" for p in pred_labels)
            st.warning(f"Detected {malicious_count} malicious flows out of {len(predictions)}.")
        
        # SHAP Explainability
        st.write("### Explainability (SHAP)")
        if st.checkbox("Generate SHAP Summary Plot"):
            with st.spinner("Computing SHAP values..."):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # Check if multi-class output (list of arrays)
                if isinstance(shap_values, list):
                    shap.summary_plot(shap_values, X, show=False, class_names=le.classes_)
                else:
                    shap.summary_plot(shap_values, X, show=False)
                    
                st.pyplot(fig)
                plt.close()
                
    except Exception as e:
        st.error(f"An error occurred during processing: {e}")
