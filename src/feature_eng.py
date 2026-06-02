import polars as pl
import os

def engineer_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Engineers network-specific L3/L4 features and drops irrelevant/highly correlated raw features
    to optimize inference latency.
    """
    print("Starting Feature Engineering...")

    # Required base columns that must exist for engineering
    required_cols = [
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets"
    ]
    
    # Check if required columns exist (case-insensitive and whitespace stripped check already done in Stage 1)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"Warning: Missing columns for feature engineering: {missing}")
        return df

    # Feature 1: Packet Rate (Packets / Flow Duration in seconds)
    # Flow Duration is typically in microseconds in CICIDS2017
    # Note: adding a small epsilon to avoid division by zero
    print("  - Calculating Packet Rate...")
    df = df.with_columns(
        (
            (pl.col("Total Fwd Packets") + pl.col("Total Backward Packets")) / 
            ((pl.col("Flow Duration") / 1e6) + 1e-6)
        ).alias("Engineered_Packet_Rate")
    )

    # Feature 2: Byte Rate (Bytes / Second)
    print("  - Calculating Byte Rate...")
    df = df.with_columns(
        (
            (pl.col("Total Length of Fwd Packets") + pl.col("Total Length of Bwd Packets")) / 
            ((pl.col("Flow Duration") / 1e6) + 1e-6)
        ).alias("Engineered_Byte_Rate")
    )

    # Feature 3: Forward/Backward Ratio (Communication Symmetry)
    print("  - Calculating Forward/Backward Ratio...")
    df = df.with_columns(
        (
            pl.col("Total Fwd Packets") / (pl.col("Total Backward Packets") + 1e-6)
        ).alias("Engineered_Fwd_Bwd_Ratio")
    )

    # Drop base features to reduce dimensionality and inference latency
    cols_to_drop = [
        "Flow Duration", 
        "Total Fwd Packets", 
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets"
    ]
    
    print(f"  - Dropping {len(cols_to_drop)} raw features to optimize latency...")
    df = df.drop(cols_to_drop)

    print("Feature Engineering Complete.")
    return df

if __name__ == "__main__":
    # Test block
    from data_ingestion import load_and_clean_data, normalize_and_clip
    
    data_path = "../data/CICIDS2017.csv"
    if os.path.exists(data_path):
        print("Running full pipeline test (Ingestion -> Feature Engineering)...")
        df_clean = load_and_clean_data(data_path)
        if df_clean is not None:
            df_features = engineer_features(df_clean)
            df_final = normalize_and_clip(df_features)
            
            print(f"\nFinal Schema after Feature Engineering & Normalization:")
            print(df_final.schema)
    else:
        print(f"Data file {data_path} not found. Please run generate_sample_data.py first.")
