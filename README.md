# Intelligent Network Intrusion Detection & Anomaly Analysis System

An end-to-end Machine Learning pipeline designed to detect malicious network traffic at scale. This system utilizes supervised classification, unsupervised anomaly detection, and highly optimized data processing to identify both known attacks and zero-day vulnerabilities in real-time.

---

## Core Motivation
Modern enterprise networks generate millions of packets across thousands of simultaneous connections. Traditional security infrastructure (like Snort or Suricata) relies heavily on static, signature-based rules. These legacy systems struggle to adapt to zero-day attacks and often generate overwhelmingly high rates of false positives. 

Building upon experience with custom L2-L4 network traffic sniffers, this project was architected to replace manual packet analysis with an automated, AI-driven pipeline. The system learns normal traffic behavior patterns and instantly isolates suspicious activity without relying on pre-defined exploit signatures.

---

## Detailed System Architecture

### 1. High-Performance Data Ingestion (`src/data_ingestion.py`)
Processing millions of network flows requires extreme efficiency. Standard libraries like Pandas are too slow and memory-intensive for large-scale network captures. 
- **Polars Engine**: We utilize `polars` for multithreaded, lazy-evaluated data ingestion. 
- **Data Sanitization**: Network captures frequently contain broken packets resulting in `NaN` or `Infinity` values (e.g., when calculating bytes-per-second on a flow that lasted 0 microseconds). The ingestion pipeline automatically scrubs these anomalies.
- **Normalization**: Features are clipped at the 1st and 99th percentiles to handle extreme outliers, followed by Min-Max scaling to stabilize the neural/tree-based gradients.

### 2. Network Feature Engineering (`src/feature_eng.py`)
Raw packet data contains dozens of features that are either highly correlated or irrelevant, leading to high inference latency. To optimize the system for sub-millisecond real-time deployment, we engineer specific L3/L4 metrics:
- **Packet Rate (Packets/sec)**: Extremely effective at identifying volumetric attacks like DDoS and UDP Floods.
- **Byte Rate (Bytes/sec)**: Critical for spotting data exfiltration anomalies.
- **Forward/Backward Ratio**: Measures the symmetry of the connection. Asymmetric flows often indicate Botnet command-and-control (C2) beacons or port scanning.
By dropping redundant base features and utilizing these engineered metrics, we drastically reduce dimensionality.

### 3. Supervised Classification (`src/supervised.py`)
To precisely detect known attack vectors, we implemented multi-class classification capable of identifying 15 specific network classes (1 Normal + 14 distinct Attack types including DDoS Hulk, PortScan, Botnets, and FTP Patator).
- **XGBoost Classifier**: Handles the severe class imbalances inherently found in network traffic (where 85%+ of traffic is benign, but some attacks appear only a few dozen times). We configure `objective='multi:softprob'` and `average='macro'` metrics to aggressively ensure rare attacks are identified. 
- **Performance**: The model operates at an inference latency of **~0.005 ms/flow** while maintaining an **Macro F1-Score > 85%**.

### 4. Unsupervised Zero-Day Detection (`src/unsupervised.py`)
Hackers constantly invent new exploits that supervised models have never seen.
- **Isolation Forest**: We train an unsupervised model strictly on `BENIGN` traffic. By learning the exact mathematical bounds of "normal" behavior, the Isolation Forest can flag highly anomalous packets (zero-day attacks) without ever needing labeled attack data.

### 5. Explainable AI / XAI (`src/explainability.py`)
Security analysts cannot blindly trust "black-box" AI predictions. They need to know *why* a flow was blocked.
- **SHAP (SHapley Additive exPlanations)**: We integrate SHAP TreeExplainers to generate visual contribution graphs. If a packet is flagged as a DDoS attack, the SHAP plot will explicitly show the analyst that the extreme `Packet Rate` was the driving factor behind the AI's decision.

### 6. Interactive Dashboard (`app/main.py`)
A comprehensive Streamlit UI that allows analysts to upload raw CSV network captures, run them through the entire Polars pipeline, execute XGBoost inference, and view both the risk scores and SHAP explainability plots in real-time.

---

## Setup and Installation

### 1. Local Environment
```bash
# Clone the repository
git clone https://github.com/your-username/network-intrusion-detection.git
cd network-intrusion-detection

# Create a virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Dataset Preparation
This project is built to ingest the [CICIDS2017 Dataset](https://www.unb.ca/cic/datasets/ids-2017.html).
1. We recommend downloading the raw CSV base files from [this Kaggle repository](https://www.kaggle.com/datasets/dhoogla/cicids2017).
2. Place the CSV file in the `data/` directory and rename it to `CICIDS2017.csv`.

### 3. Running the Training Pipeline
If you wish to re-train the models from scratch on your own machine:
```bash
cd src
python data_ingestion.py
python feature_eng.py
python supervised.py
python unsupervised.py
python explainability.py
```

### 4. Running the Dashboard
To start the Streamlit interactive dashboard:
```bash
streamlit run app/main.py
```

#### Live Interactive NIDS (Network Intrusion Detection System)
The dashboard includes a real-time Live NIDS tab to monitor active network cards:
*   **Interface Selection**: Capture live network traffic from interfaces like `eth0`, `lo`, etc.
*   **Rootless Simulation**: Includes a built-in mock packet generator to simulate and test attack detections without requiring root socket privileges.
*   **On-Demand Explainability**: Click any active alert to run local SHAP explanation plots instantly in the dashboard.

### 5. Running via Docker
```bash
docker build -t network-ids-dashboard .
docker run -p 8501:8501 network-ids-dashboard
```
