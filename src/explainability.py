import polars as pl
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os

def generate_shap_explanations(df: pl.DataFrame, model_path="../models/xgboost_advanced.xgb", output_dir="../models/"):
    """
    Integrates SHAP to explain XGBoost predictions, identifying which engineered
    network features contribute most heavily to attack detection.
    """
    print("Starting Explainability (SHAP) Phase...")
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Train supervised models first.")
        return None

    # Load trained XGBoost model
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(model_path)
    
    # Prepare data
    df_pd = df.to_pandas()
    X = df_pd.drop(columns=["Label"])
    
    # SHAP explainer
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(xgb_model)
    
    # Explain a sample of the data to save time and memory (e.g., 500 random flows)
    X_sample = X.sample(n=min(500, len(X)), random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    print("Generating SHAP summary plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "shap_summary.png")
    plt.savefig(summary_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"SHAP summary plot saved to {summary_path}")
    
    return explainer, shap_values, X_sample

if __name__ == "__main__":
    from data_ingestion import load_and_clean_data, normalize_and_clip
    from feature_eng import engineer_features
    
    data_path = "../data/CICIDS2017.csv"
    if os.path.exists(data_path):
        df = load_and_clean_data(data_path)
        df = engineer_features(df)
        df = normalize_and_clip(df)
        generate_shap_explanations(df)
    else:
        print("Data not found.")
