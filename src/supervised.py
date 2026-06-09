import polars as pl
import xgboost as xgb
import time
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder

def train_and_evaluate_supervised(df: pl.DataFrame, model_dir="../models"):
    """
    Trains a Random Forest baseline and an advanced XGBoost model.
    Evaluates classification metrics and critically, average inference latency.
    """
    print("Starting Supervised Modeling Phase...")
    os.makedirs(model_dir, exist_ok=True)
    
    # Pandas is used for Scikit-Learn/XGBoost compatibility
    df_pd = df.to_pandas()
    
    X = df_pd.drop(columns=["Label"])
    y_raw = df_pd["Label"]
    
    # Encode labels for multi-class classification
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    
    # Save LabelEncoder for app decoding
    with open(os.path.join(model_dir, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    import pandas as pd
    print(f"Class imbalance in train: {pd.Series(y_train).value_counts(normalize=True).to_dict()}")

    # 1. Baseline: Random Forest
    print("\n--- Training Random Forest Baseline ---")
    rf_model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    
    start_train = time.time()
    rf_model.fit(X_train, y_train)
    print(f"RF Training Time: {time.time() - start_train:.2f} seconds")
    
    # Evaluate RF Latency
    start_infer = time.time()
    rf_preds = rf_model.predict(X_test)
    rf_infer_time = time.time() - start_infer
    rf_latency_ms = (rf_infer_time / len(X_test)) * 1000
    
    print(f"Random Forest Macro F1-Score: {f1_score(y_test, rf_preds, average='macro'):.4f}")
    print(f"Random Forest Average Inference Latency: {rf_latency_ms:.4f} ms/flow")
    
    with open(os.path.join(model_dir, "random_forest_baseline.pkl"), "wb") as f:
        pickle.dump(rf_model, f)

    # 2. Advanced: XGBoost
    print("\n--- Training XGBoost Classifier ---")
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective='multi:softprob',
        num_class=len(le.classes_),
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    )
    
    start_train = time.time()
    xgb_model.fit(X_train, y_train)
    print(f"XGBoost Training Time: {time.time() - start_train:.2f} seconds")
    
    # Evaluate XGBoost Latency
    start_infer = time.time()
    xgb_preds = xgb_model.predict(X_test)
    xgb_infer_time = time.time() - start_infer
    xgb_latency_ms = (xgb_infer_time / len(X_test)) * 1000
    
    xgb_f1 = f1_score(y_test, xgb_preds, average='macro')
    print(f"XGBoost Precision (Macro): {precision_score(y_test, xgb_preds, average='macro', zero_division=0):.4f}")
    print(f"XGBoost Recall (Macro): {recall_score(y_test, xgb_preds, average='macro', zero_division=0):.4f}")
    print(f"XGBoost F1-Score (Macro): {xgb_f1:.4f}")
    print(f"XGBoost Average Inference Latency: {xgb_latency_ms:.4f} ms/flow")
    
    if xgb_f1 > 0.95:
        print("Target F1-Score (>0.95) achieved.")
    
    xgb_model.save_model(os.path.join(model_dir, "xgboost_advanced.xgb"))
    print("\nModels saved to models/ directory.")

if __name__ == "__main__":
    from data_ingestion import load_and_clean_data, fit_and_save_scaler, load_and_apply_scaler
    from feature_eng import engineer_features
    
    data_path = "../data/CICIDS2017.csv"
    if os.path.exists(data_path):
        df = load_and_clean_data(data_path)
        df = engineer_features(df)
        
        # Fit and save scaler, then apply it to training data
        scaler_path = "../models/scaler_params.pkl"
        fit_and_save_scaler(df, scaler_path=scaler_path)
        df = load_and_apply_scaler(df, scaler_path=scaler_path)
        
        train_and_evaluate_supervised(df)
    else:
        print("Data not found.")
