import pandas as pd
import numpy as np
import os

def generate_synthetic_cicids2017(num_rows=10000, output_path="../data/CICIDS2017.csv"):
    """
    Generates a synthetic dataset mimicking the CICIDS2017 dataset structure 
    to allow for pipeline development and testing without needing the massive raw files.
    """
    np.random.seed(42)
    
    # Simulating 80% normal, 20% malicious (DDoS, PortScan, Botnet)
    labels = np.random.choice(
        ['BENIGN', 'DDoS', 'PortScan', 'Bot'], 
        size=num_rows, 
        p=[0.8, 0.1, 0.08, 0.02]
    )
    
    # Base features
    flow_duration = np.random.randint(1000, 10000000, size=num_rows)
    tot_fwd_pkts = np.random.randint(1, 100, size=num_rows)
    tot_bwd_pkts = np.random.randint(0, 100, size=num_rows)
    tot_len_fwd = tot_fwd_pkts * np.random.randint(40, 1500, size=num_rows)
    tot_len_bwd = tot_bwd_pkts * np.random.randint(40, 1500, size=num_rows)
    
    # Calculate rates (introducing some inf/nan for pipeline testing)
    flow_bytes_s = (tot_len_fwd + tot_len_bwd) / (flow_duration / 1e6)
    flow_pkts_s = (tot_fwd_pkts + tot_bwd_pkts) / (flow_duration / 1e6)
    
    # Introduce anomalies to test ingestion script (Inf and NaN)
    inf_indices = np.random.choice(num_rows, size=int(num_rows * 0.01), replace=False)
    flow_bytes_s[inf_indices] = np.inf
    
    nan_indices = np.random.choice(num_rows, size=int(num_rows * 0.01), replace=False)
    flow_pkts_s[nan_indices] = np.nan
    
    df = pd.DataFrame({
        ' Flow Duration ': flow_duration,  # Note the intentional spaces to test strip()
        ' Total Fwd Packets': tot_fwd_pkts,
        ' Total Backward Packets': tot_bwd_pkts,
        'Total Length of Fwd Packets ': tot_len_fwd,
        ' Total Length of Bwd Packets': tot_len_bwd,
        'Flow Bytes/s': flow_bytes_s,
        ' Flow Packets/s': flow_pkts_s,
        'Label': labels
    })
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset created at {output_path} with {num_rows} rows.")

if __name__ == "__main__":
    generate_synthetic_cicids2017()
