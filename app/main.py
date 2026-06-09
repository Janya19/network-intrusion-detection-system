import streamlit as st
import polars as pl
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os
import sys
import pickle
import numpy as np
import time

# Add src directory to path to import pipeline modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from feature_eng import engineer_features
from data_ingestion import load_and_apply_scaler
from flow_tracker import SnifferWorker, calculate_severity_score, get_severity_label

st.set_page_config(page_title="Intelligent Network Intrusion Detection", layout="wide")
pd.set_option("styler.render.max_elements", 1000000)

# Custom premium styling
st.markdown("""
    <style>
    .stApp {
        background-color: #0d0e15;
        color: #f0f2f6;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }
    .status-active {
        color: #00ff66;
        font-weight: bold;
        animation: pulse 1.5s infinite alternate;
    }
    .status-inactive {
        color: #ff3b30;
        font-weight: bold;
    }
    @keyframes pulse {
        from { opacity: 0.6; }
        to { opacity: 1; }
    }
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent;
        border-bottom: 2px solid rgba(255, 255, 255, 0.1);
        padding: 0;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 16px;
        color: #8a8d9a;
        padding: 12px 24px;
        border-radius: 4px 4px 0 0;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #00ffd0;
    }
    .stTabs [aria-selected="true"] {
        color: #00ffd0 !important;
        border-bottom: 2px solid #00ffd0 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛡️ Intelligent Network Intrusion Detection System")
st.markdown("An AI-driven Network Security operations suite leveraging XGBoost classifiers, Isolation Forest anomalies, and SHAP explainability.")

# Load Models and LabelEncoder
@st.cache_resource
def load_models_and_encoder():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'xgboost_advanced.xgb')
    encoder_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'label_encoder.pkl')
    scaler_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'scaler_params.pkl')
    iso_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'isolation_forest.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(encoder_path) or not os.path.exists(iso_path):
        return None, None, None, None
        
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    
    with open(encoder_path, 'rb') as f:
        le = pickle.load(f)
        
    with open(iso_path, 'rb') as f:
        iso_forest = pickle.load(f)
        
    return model, le, scaler_path, iso_forest

model, le, scaler_path, iso_forest = load_models_and_encoder()

if model is None or le is None or scaler_path is None or iso_forest is None:
    st.error("Model, LabelEncoder, Scaler, or Anomaly Forest parameters not found. Please ensure they exist in models/ directory.")
    st.stop()

# Local SHAP explainer function for single flows
def plot_local_shap(model, le, X_row, predicted_label):
    try:
        explainer = shap.TreeExplainer(model)
        # Drop metadata column prefixes starting with '_' if present
        X_clean = X_row[[c for c in X_row.columns if not c.startswith('_')]]
        shap_values = explainer.shap_values(X_clean)
        
        # If display label is SUSPICIOUS_ANOMALY, we explain the BENIGN output of the supervised model
        class_label = 'BENIGN' if predicted_label == 'SUSPICIOUS_ANOMALY' else predicted_label
        class_idx = list(le.classes_).index(class_label)
        
        # Handle different SHAP output formats (list or 3D numpy array)
        if isinstance(shap_values, list):
            sv = shap_values[class_idx][0]
        elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
            sv = shap_values[0, :, class_idx]
        else:
            sv = shap_values[0]
            
        fig, ax = plt.subplots(figsize=(10, 4.5))
        features = X_clean.columns
        # Get top 8 absolute contributors
        indices = np.argsort(np.abs(sv))[-8:]
        
        # Colors: red for push to class, green for push away
        colors = ['#ff4d4d' if val > 0 else '#2ecc71' for val in sv[indices]]
        
        ax.barh(np.array(features)[indices], sv[indices], color=colors)
        ax.set_title(f"Feature Contributions for Class: {class_label}", fontsize=12, color='white')
        ax.set_xlabel("SHAP Impact Value", color='white')
        ax.tick_params(colors='white')
        ax.grid(True, linestyle='--', alpha=0.1)
        fig.patch.set_facecolor('#0d0e15')
        ax.set_facecolor('#0d0e15')
        plt.tight_layout()
        return fig
    except Exception as e:
        st.error(f"Could not compute SHAP plot: {e}")
        return None

# Styling helper for severity levels
def style_severity_level(val):
    if val == 'Critical': return 'background-color: rgba(231, 76, 60, 0.3); color: #ff4d4d; font-weight: bold;'
    elif val == 'High': return 'background-color: rgba(211, 84, 0, 0.25); color: #ff9f43; font-weight: bold;'
    elif val == 'Medium': return 'background-color: rgba(243, 156, 18, 0.2); color: #f39c12; font-weight: bold;'
    elif val == 'Low': return 'background-color: rgba(52, 152, 219, 0.15); color: #54a0ff; font-weight: bold;'
    return 'background-color: rgba(46, 204, 113, 0.15); color: #2ecc71;'

# Tabs
tab1, tab2 = st.tabs(["📁 Batch Capture Analysis", "📡 Live NIDS (Packet Sniffer)"])

# ================= TAB 1: BATCH CAPTURE =================
with tab1:
    st.header("Upload Offline Network PCAP / Flow CSV")
    uploaded_file = st.file_uploader("Upload Network Traffic CSV", type=["csv"], key="batch_uploader")
    
    if uploaded_file is not None:
        st.write("### Processing Data...")
        try:
            df = pl.read_csv(uploaded_file, ignore_errors=True)
            cleaned_columns = [col.strip() for col in df.columns]
            df = df.rename(dict(zip(df.columns, cleaned_columns)))
            
            # Check required columns
            required_cols = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Fwd Packets Length Total", "Bwd Packets Length Total"]
            missing = [c for c in required_cols if c not in df.columns]
            if missing:
                st.error(f"Missing required columns in CSV: {missing}")
            else:
                st.success(f"Successfully loaded {df.height:,} rows.")
                
                with st.spinner("Engineering L3/L4 Features & Normalizing..."):
                    df_features = engineer_features(df)
                    # Apply fixed scaling boundaries instead of eager normalization (Bug Fix)
                    df_normalized = load_and_apply_scaler(df_features, scaler_path=scaler_path)
                
                st.write("### Intrusion Detection & Severity Scoring Results")
                with st.spinner("Running Supervised & Unsupervised Inference..."):
                    df_pd = df_normalized.to_pandas()
                    if "Label" in df_pd.columns:
                        X = df_pd.drop(columns=["Label"])
                    else:
                        X = df_pd
                        
                    # Reorder columns to match booster feature names exactly
                    from flow_tracker import FEATURE_ORDER
                    X = X[FEATURE_ORDER]
                    
                    pred_numeric = model.predict(X)
                    probs = model.predict_proba(X).max(axis=1) 
                    pred_labels = le.inverse_transform(pred_numeric)
                    
                    # Calculate composite severity scores for the batch
                    severity_scores = []
                    severity_labels = []
                    display_predictions = []
                    
                    for idx in range(len(X)):
                        row_features = X.iloc[[idx]]
                        pred = pred_labels[idx]
                        conf = probs[idx]
                        
                        score = calculate_severity_score(pred, conf, row_features, iso_forest)
                        label, _, _ = get_severity_label(score)
                        
                        display_pred = pred
                        if pred == 'BENIGN' and score >= 20.0:
                            display_pred = 'SUSPICIOUS_ANOMALY'
                            
                        severity_scores.append(score)
                        severity_labels.append(label)
                        display_predictions.append(display_pred)
                    
                    display_df = X.copy()
                    display_df["Prediction"] = display_predictions
                    display_df["Severity Score"] = severity_scores
                    display_df["Severity Level"] = severity_labels
                    display_df["Confidence Score"] = probs
                    
                    # Order columns nicely to show predictions first
                    cols_front = ["Prediction", "Severity Score", "Severity Level", "Confidence Score"]
                    display_df = display_df[cols_front + [c for c in display_df.columns if c not in cols_front]]
                    
                    st.dataframe(display_df.style.map(
                        style_severity_level,
                        subset=["Severity Level"]
                    ), height=350)
                    
                    malicious_count = sum(p != "BENIGN" for p in display_predictions)
                    if malicious_count > 0:
                        st.warning(f"Detected {malicious_count} malicious/anomalous flows out of {len(pred_numeric)}.")
                    else:
                        st.success("All flows classified as BENIGN (Normal).")
                
                # Global SHAP
                st.write("### Explainability (SHAP)")
                if st.checkbox("Generate Batch SHAP Summary Plot"):
                    with st.spinner("Computing SHAP values..."):
                        explainer = shap.TreeExplainer(model)
                        shap_values = explainer.shap_values(X)
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
                            shap_values_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
                            shap.summary_plot(shap_values_list, X, show=False, class_names=le.classes_)
                        elif isinstance(shap_values, list):
                            shap.summary_plot(shap_values, X, show=False, class_names=le.classes_)
                        else:
                            shap.summary_plot(shap_values, X, show=False)
                        st.pyplot(fig)
                        plt.close()
        except Exception as e:
            st.error(f"An error occurred: {e}")

# ================= TAB 2: LIVE NIDS SNIFFER =================
with tab2:
    st.header("Real-Time Interactive NIDS")
    
    # Retrieve interfaces safely
    try:
        from scapy.all import get_if_list
        interfaces = get_if_list()
    except Exception:
        interfaces = ["any", "eth0", "wlan0", "lo"]
        
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        selected_iface = st.selectbox("Select Network Interface", interfaces)
    with col2:
        mock_mode = st.checkbox("Simulate Mock Traffic (Rootless)", value=True, help="Simulate realistic traffic alerts without root permissions.")
    with col3:
        st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)
        if st.session_state.get("sniffing_active", False):
            status_text = "<span class='status-active'>● ACTIVE</span>"
        else:
            status_text = "<span class='status-inactive'>● INACTIVE</span>"
        st.markdown(f"NIDS Status: {status_text}", unsafe_allow_html=True)
        
    start_col, stop_col, _ = st.columns([1, 1, 4])
    
    # SNIFFER WORKER LIFECYCLE CONTROLLER
    if start_col.button("Start NIDS", use_container_width=True, disabled=st.session_state.get("sniffing_active", False)):
        worker = SnifferWorker(selected_iface, model, le, scaler_path, iso_forest=iso_forest, mock=mock_mode)
        worker.start()
        st.session_state.sniffer_worker = worker
        st.session_state.sniffing_active = True
        st.rerun()
        
    if stop_col.button("Stop NIDS", use_container_width=True, disabled=not st.session_state.get("sniffing_active", False)):
        if "sniffer_worker" in st.session_state:
            st.session_state.sniffer_worker.stop()
            del st.session_state.sniffer_worker
        st.session_state.sniffing_active = False
        st.rerun()

    # RENDER LIVE CONSOLE AND STATISTICS
    if st.session_state.get("sniffing_active", False) and "sniffer_worker" in st.session_state:
        worker = st.session_state.sniffer_worker
        stats = worker.get_stats()
        flows = stats['flows']
        
        # Calculate running stats
        avg_severity = np.mean([f['severity_score'] for f in flows]) if flows else 0.0
        
        # KPI Metrics Layout
        card_col1, card_col2, card_col3 = st.columns(3)
        with card_col1:
            st.metric(label="Packets Captured", value=f"{stats['packets']:,}")
        with card_col2:
            st.metric(label="Active Tracking Flows", value=stats['active'])
        with card_col3:
            st.metric(
                label="Avg Threat Severity (0-100)", 
                value=f"{avg_severity:.1f}", 
                delta=f"+{stats['alerts']} Intrusions" if stats['alerts'] > 0 else "0 Alerts",
                delta_color="inverse"
            )
            
        # Alerts Console
        st.write("### Live Alerts Logs")
        
        if not flows:
            st.info("Sniffer running. Waiting for network flows to complete/expire...")
        else:
            # Display flows table
            df_live = pd.DataFrame(flows)
            # drop raw features for clean table display
            df_display = df_live.drop(columns=['raw_features'])
            df_display = df_display.iloc[::-1] # Show newest first
            
            # Select column order to emphasize severity
            display_cols = ['timestamp', 'src_ip', 'sport', 'dst_ip', 'dport', 'protocol', 'prediction', 'severity_score', 'severity_label', 'confidence']
            df_display = df_display[display_cols]
            
            st.dataframe(df_display.style.map(
                style_severity_level,
                subset=["severity_label"]
            ), height=250)
            
            # Local Explainability Panel
            st.write("### On-Demand Packet Investigation")
            alert_indices = [f"[{i}] {flow['timestamp']} | {flow['src_ip']}:{flow['sport']} -> {flow['dst_ip']}:{flow['dport']} | {flow['prediction']} (Severity: {flow['severity_score']})" for i, flow in enumerate(flows)]
            selected_alert_str = st.selectbox("Select Active Alert to Investigate", alert_indices, index=len(alert_indices)-1)
            
            if selected_alert_str:
                selected_idx = int(selected_alert_str.split("]")[0].replace("[", ""))
                selected_flow = flows[selected_idx]
                
                st.write(f"**Investigating flow:** `{selected_flow['src_ip']}:{selected_flow['sport']} -> {selected_flow['dst_ip']}:{selected_flow['dport']}` ({selected_flow['protocol']})")
                st.write(f"**Model Confidence:** `{selected_flow['confidence']:.2%}` | **Severity level:** `{selected_flow['severity_label']}` (`{selected_flow['severity_score']}/100`)")
                
                if st.button("Generate SHAP Explainability Plot"):
                    with st.spinner("Computing local feature contribution values..."):
                        fig = plot_local_shap(model, le, selected_flow['raw_features'], selected_flow['prediction'])
                        if fig:
                            st.pyplot(fig)
                            plt.close()
                            
        # Periodic refresh loop
        time.sleep(1.0)
        st.rerun()
    else:
        st.info("NIDS is inactive. Select options above and click 'Start NIDS' to monitor interface traffic.")
