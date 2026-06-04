import polars as pl
import os
import pickle
import time
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

def train_and_evaluate_unsupervised(df: pl.DataFrame, model_dir="../models"):
    """
    Trains an Isolation Forest strictly on 'Normal' (BENIGN) traffic.
    Tests against a mixed set to simulate zero-day attack detection.
    """
    print("Starting Unsupervised Anomaly Detection Phase...")
    os.makedirs(model_dir, exist_ok=True)
    
    df_pd = df.to_pandas()
    
    # Split into normal and anomalous
    normal_data = df_pd[df_pd["Label"] == 'BENIGN']
    anomalous_data = df_pd[df_pd["Label"] != 'BENIGN']
    
    print(f"Total Normal Flows: {len(normal_data)}")
    print(f"Total Anomalous Flows: {len(anomalous_data)}")
    
    # We will train strictly on 80% of normal data
    train_normal = normal_data.sample(frac=0.8, random_state=42)
    
    # Test set will be the remaining 20% of normal data + ALL anomalous data
    test_normal = normal_data.drop(train_normal.index)
    test_data = pl.concat([pl.DataFrame(test_normal), pl.DataFrame(anomalous_data)]).to_pandas()
    
    X_train = train_normal.drop(columns=["Label"])
    
    X_test = test_data.drop(columns=["Label"])
    y_test_raw = test_data["Label"]
    
    # Isolation Forest predicts 1 for normal, -1 for anomaly.
    # We will map our ground truth: BENIGN -> 1, Attack -> -1 for scoring
    y_test_binary = y_test_raw.apply(lambda x: 1 if x == 'BENIGN' else -1)
    
    print("\n--- Training Isolation Forest ---")
    print(f"Training strictly on {len(X_train)} normal traffic flows...")
    
    # contamination="auto" or a very small float since train data is "pure" normal
    iso_forest = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=-1)
    
    start_train = time.time()
    iso_forest.fit(X_train)
    print(f"Isolation Forest Training Time: {time.time() - start_train:.2f} seconds")
    
    print("\n--- Testing Isolation Forest (Zero-Day Simulation) ---")
    start_infer = time.time()
    preds = iso_forest.predict(X_test)
    infer_time = time.time() - start_infer
    latency_ms = (infer_time / len(X_test)) * 1000
    
    f1 = f1_score(y_test_binary, preds, pos_label=-1) # Measuring F1 for the anomaly class
    
    print(f"Isolation Forest Precision (Anomaly): {precision_score(y_test_binary, preds, pos_label=-1):.4f}")
    print(f"Isolation Forest Recall (Anomaly): {recall_score(y_test_binary, preds, pos_label=-1):.4f}")
    print(f"Isolation Forest F1-Score (Anomaly): {f1:.4f}")
    print(f"Isolation Forest Average Inference Latency: {latency_ms:.4f} ms/flow")
    
    with open(os.path.join(model_dir, "isolation_forest.pkl"), "wb") as f:
        pickle.dump(iso_forest, f)
        
    print("\nUnsupervised Model saved to models/ directory.")

if __name__ == "__main__":
    from data_ingestion import load_and_clean_data, normalize_and_clip
    from feature_eng import engineer_features
    
    data_path = "../data/CICIDS2017.csv"
    if os.path.exists(data_path):
        df = load_and_clean_data(data_path)
        df = engineer_features(df)
        df = normalize_and_clip(df)
        train_and_evaluate_unsupervised(df)
    else:
        print("Data not found.")
