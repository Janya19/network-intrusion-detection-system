import polars as pl
import os
import pickle

def load_and_clean_data(file_path: str) -> pl.DataFrame:
    """
    Loads network traffic data using Polars, cleans column names, handles missing/infinite values,
    and returns a clean DataFrame.
    """
    print(f"Loading data from {file_path}...")
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return None
        
    try:
        # Use lazy evaluation for massive files
        df_lazy = pl.scan_csv(file_path, ignore_errors=True)
    except Exception as e:
        print(f"Error scanning file: {e}")
        return None

    # Clean column names: strip leading/trailing whitespace
    print("Cleaning column names...")
    cleaned_columns = [col.strip() for col in df_lazy.columns]
    df_lazy = df_lazy.rename(dict(zip(df_lazy.columns, cleaned_columns)))

    print("Cleaning missing and infinite values...")
    # Get numeric columns to check for infinity
    # Since we are using scan_csv, we need to apply inf replacement expressions.
    # We replace 'Infinity' and '-Infinity' string literals if they were parsed as strings,
    # or float('inf') if parsed as floats. Polars handle them effectively with expressions.
    
    exprs = []
    for col in df_lazy.columns:
        # A robust way to handle both string 'Infinity' and float infs in polars without strict schema checks
        # is to cast to String, check, and replace, or use pl.when().
        # For simplicity and performance, we'll try to cast to Float64 and replace infs.
        if col != "Label": # Assuming 'Label' is our target string class
            exprs.append(
                pl.when(pl.col(col).cast(pl.Utf8) == "Infinity").then(None)
                .when(pl.col(col).cast(pl.Utf8) == "-Infinity").then(None)
                .when(pl.col(col).cast(pl.Utf8) == "NaN").then(None)
                .otherwise(pl.col(col))
                .cast(pl.Float64, strict=False) # Cast valid numbers back to float
                .alias(col)
            )
        else:
            exprs.append(pl.col(col).str.to_uppercase().alias(col))

    df_lazy = df_lazy.with_columns(exprs)

    # Execute the query and drop nulls
    print("Executing query and dropping null rows...")
    df = df_lazy.collect().drop_nulls()

    return df

def fit_and_save_scaler(df: pl.DataFrame, scaler_path: str = "../models/scaler_params.pkl", target_col: str = "Label") -> dict:
    """
    Fits outlier clipping boundaries (1st and 99th percentiles) and Min-Max normalization parameters
    on the training DataFrame, and saves them to a pickle file.
    """
    print(f"Fitting scaler parameters and saving to {scaler_path}...")
    numerical_cols = [col for col in df.columns if df.schema[col] in [pl.Float64, pl.Float32] and col != target_col]
    
    scaler_params = {}
    
    for col in numerical_cols:
        lower_bound = df[col].quantile(0.01)
        upper_bound = df[col].quantile(0.99)
        
        # Calculate min/max after clipping to match eager clipping
        if lower_bound is not None and upper_bound is not None:
            clipped_col = pl.when(pl.col(col) < lower_bound).then(lower_bound)\
                            .when(pl.col(col) > upper_bound).then(upper_bound)\
                            .otherwise(pl.col(col))
            temp_df = df.with_columns(clipped_col.alias(col))
            col_min = temp_df[col].min()
            col_max = temp_df[col].max()
        else:
            lower_bound = None
            upper_bound = None
            col_min = df[col].min()
            col_max = df[col].max()
            
        scaler_params[col] = {
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'min': col_min,
            'max': col_max
        }
        
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler_params, f)
        
    print(f"Scaler parameters successfully saved.")
    return scaler_params

def load_and_apply_scaler(df: pl.DataFrame, scaler_path: str = "../models/scaler_params.pkl", target_col: str = "Label") -> pl.DataFrame:
    """
    Loads saved scaling parameters and applies clipping and Min-Max scaling to the DataFrame.
    """
    if not os.path.exists(scaler_path):
        print(f"Warning: Scaler parameters not found at {scaler_path}. Falling back to eager scaling.")
        return normalize_and_clip(df, target_col)
        
    with open(scaler_path, "rb") as f:
        scaler_params = pickle.load(f)
        
    clip_exprs = []
    norm_exprs = []
    
    for col, params in scaler_params.items():
        if col not in df.columns:
            continue
            
        lower_bound = params['lower_bound']
        upper_bound = params['upper_bound']
        col_min = params['min']
        col_max = params['max']
        
        # Step 1: Clipping
        if lower_bound is not None and upper_bound is not None:
            clip_expr = pl.when(pl.col(col) < lower_bound).then(lower_bound)\
                          .when(pl.col(col) > upper_bound).then(upper_bound)\
                          .otherwise(pl.col(col))\
                          .alias(col)
        else:
            clip_expr = pl.col(col)
        clip_exprs.append(clip_expr)
        
        # Step 2: Normalization
        if col_max is not None and col_min is not None and col_max > col_min:
            norm_expr = (((pl.col(col) - col_min) / (col_max - col_min)).alias(col))
        else:
            norm_expr = pl.lit(0.0).alias(col)
        norm_exprs.append(norm_expr)
        
    if clip_exprs:
        df = df.with_columns(clip_exprs)
    if norm_exprs:
        df = df.with_columns(norm_exprs)
        
    return df

def normalize_and_clip(df: pl.DataFrame, target_col: str = "Label") -> pl.DataFrame:
    """
    Clips extreme outliers (1st and 99th percentile) and normalizes numerical columns using Min-Max scaling.
    """
    numerical_cols = [col for col in df.columns if df.schema[col] in [pl.Float64, pl.Float32] and col != target_col]
    
    if not numerical_cols:
        return df

    print("Clipping outliers (1st and 99th percentiles)...")
    clip_exprs = []
    for col in numerical_cols:
        lower_bound = df[col].quantile(0.01)
        upper_bound = df[col].quantile(0.99)
        
        # If quantiles fail to compute (e.g. empty), fallback to column
        if lower_bound is None or upper_bound is None:
            clip_exprs.append(pl.col(col))
        else:
            clip_exprs.append(
                pl.when(pl.col(col) < lower_bound).then(lower_bound)
                .when(pl.col(col) > upper_bound).then(upper_bound)
                .otherwise(pl.col(col))
                .alias(col)
            )
            
    df = df.with_columns(clip_exprs)

    print("Normalizing features (Min-Max Scaling)...")
    norm_exprs = []
    for col in numerical_cols:
        col_min = df[col].min()
        col_max = df[col].max()
        
        if col_max is not None and col_min is not None and col_max > col_min:
            norm_exprs.append(((pl.col(col) - col_min) / (col_max - col_min)).alias(col))
        else:
            # If min == max, feature has no variance, set to 0
            norm_exprs.append(pl.lit(0.0).alias(col))
            
    df = df.with_columns(norm_exprs)

            
    return df

def generate_eda_summary(df: pl.DataFrame, target_col: str = "Label"):
    """
    Prints a brief EDA summary including row count, memory usage, and class distribution.
    """
    print("\n" + "="*30)
    print("         EDA SUMMARY")
    print("="*30)
    print(f"Total Rows: {df.height:,}")
    print(f"Total Columns: {df.width:,}")
    print(f"Estimated Memory Usage: {df.estimated_size('mb'):.2f} MB")
    
    print("\nClass Distribution (Normal vs Malicious):")
    if target_col in df.columns:
        class_dist = df.group_by(target_col).len(name="count").sort("count", descending=True)
        total_rows = df.height
        for row in class_dist.iter_rows():
            label = row[0]
            count = row[1]
            percentage = (count / total_rows) * 100
            print(f"  - {label}: {count:,} ({percentage:.2f}%)")
    else:
        print(f"Target column '{target_col}' not found.")
    print("="*30 + "\n")

if __name__ == "__main__":
    # Example usage for testing the pipeline
    # We assume the user has placed the dataset here:
    data_path = "../data/CICIDS2017.csv"
    
    df_clean = load_and_clean_data(data_path)
    if df_clean is not None:
        df_processed = normalize_and_clip(df_clean)
        generate_eda_summary(df_processed)
        
        # Optionally, save the cleaned data for the next stages
        # output_path = "../data/CICIDS2017_cleaned.csv"
        # df_processed.write_csv(output_path)
        # print(f"Cleaned data saved to {output_path}")
