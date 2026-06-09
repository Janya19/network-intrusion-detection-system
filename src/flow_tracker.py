import time
import numpy as np
import pandas as pd
from scapy.all import IP, TCP, UDP

class NetworkFlow:
    def __init__(self, src_ip, src_port, dst_ip, dst_port, protocol):
        self.src_ip = src_ip
        self.src_port = src_port
        self.dst_ip = dst_ip
        self.dst_port = dst_port
        self.protocol = protocol
        
        self.first_time = time.time()
        self.last_time = self.first_time
        
        self.fwd_lengths = []
        self.bwd_lengths = []
        
        self.fwd_timestamps = []
        self.bwd_timestamps = []
        
        # TCP Flags
        self.fin_count = 0
        self.syn_count = 0
        self.rst_count = 0
        self.psh_count = 0
        self.ack_count = 0
        self.urg_count = 0
        self.cwe_count = 0
        self.ece_count = 0
        
        # Headers
        self.fwd_header_len = 0
        self.bwd_header_len = 0
        
        # Windows
        self.init_fwd_win = 0
        self.init_bwd_win = 0
        
        # Active Data Packets
        self.fwd_act_data_pkts = 0

    def add_packet(self, packet, direction):
        current_time = float(packet.time)
        self.last_time = current_time
        
        # Length of packet IP payload/total length
        length = len(packet)
        
        # TCP flag tracking
        if packet.haslayer(TCP):
            flags = packet[TCP].flags
            if flags & 0x01: self.fin_count += 1
            if flags & 0x02: self.syn_count += 1
            if flags & 0x04: self.rst_count += 1
            if flags & 0x08: self.psh_count += 1
            if flags & 0x10: self.ack_count += 1
            if flags & 0x20: self.urg_count += 1
            if flags & 0x40: self.ece_count += 1
            if flags & 0x80: self.cwe_count += 1
            
            # Header length
            header_len = len(packet[TCP])
            
            # Init window
            win = packet[TCP].window
            
            # Active data packets (payload > 0)
            payload_len = len(packet[TCP].payload)
        else:
            header_len = 8 if packet.haslayer(UDP) else 0
            win = 0
            payload_len = len(packet[UDP].payload) if packet.haslayer(UDP) else 0
            
        if direction == 'fwd':
            self.fwd_lengths.append(length)
            self.fwd_timestamps.append(current_time)
            self.fwd_header_len += header_len
            if len(self.fwd_lengths) == 1:
                self.init_fwd_win = win
            if payload_len > 0:
                self.fwd_act_data_pkts += 1
        else:
            self.bwd_lengths.append(length)
            self.bwd_timestamps.append(current_time)
            self.bwd_header_len += header_len
            if len(self.bwd_lengths) == 1:
                self.init_bwd_win = win

    def get_duration(self):
        return max(0.0, self.last_time - self.first_time)

    def to_features(self):
        duration_sec = self.get_duration()
        duration_ms = duration_sec * 1000.0
        duration_us = duration_sec * 1e6
        
        fwd_count = len(self.fwd_lengths)
        bwd_count = len(self.bwd_lengths)
        total_count = fwd_count + bwd_count
        
        fwd_len_sum = sum(self.fwd_lengths)
        bwd_len_sum = sum(self.bwd_lengths)
        total_len_sum = fwd_len_sum + bwd_len_sum
        
        # Stats functions
        def get_stats(lst):
            if not lst:
                return 0.0, 0.0, 0.0, 0.0
            return float(np.max(lst)), float(np.min(lst)), float(np.mean(lst)), float(np.std(lst) if len(lst) > 1 else 0.0)
            
        f_max, f_min, f_mean, f_std = get_stats(self.fwd_lengths)
        b_max, b_min, b_mean, b_std = get_stats(self.bwd_lengths)
        all_max, all_min, all_mean, all_std = get_stats(self.fwd_lengths + self.bwd_lengths)
        all_var = float(np.var(self.fwd_lengths + self.bwd_lengths) if total_count > 1 else 0.0)
        
        # Inter-arrival times (IATs)
        def get_iats(timestamps):
            if len(timestamps) < 2:
                return []
            return [t2 - t1 for t1, t2 in zip(timestamps[:-1], timestamps[1:])]
            
        fwd_iats = get_iats(self.fwd_timestamps)
        bwd_iats = get_iats(self.bwd_timestamps)
        all_iats = get_iats(sorted(self.fwd_timestamps + self.bwd_timestamps))
        
        def get_iat_stats(iats):
            if not iats:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            total = sum(iats) * 1e6 # in microseconds
            mean = np.mean(iats) * 1e6
            std = (np.std(iats) if len(iats) > 1 else 0.0) * 1e6
            mx = np.max(iats) * 1e6
            mn = np.min(iats) * 1e6
            return total, mean, std, mx, mn
            
        flow_iat_tot, flow_iat_mean, flow_iat_std, flow_iat_max, flow_iat_min = get_iat_stats(all_iats)
        fwd_iat_tot, fwd_iat_mean, fwd_iat_std, fwd_iat_max, fwd_iat_min = get_iat_stats(fwd_iats)
        bwd_iat_tot, bwd_iat_mean, bwd_iat_std, bwd_iat_max, bwd_iat_min = get_iat_stats(bwd_iats)
        
        # Rates
        flow_bytes_s = total_len_sum / (duration_sec + 1e-6)
        flow_pkts_s = total_count / (duration_sec + 1e-6)
        fwd_pkts_s = fwd_count / (duration_sec + 1e-6)
        bwd_pkts_s = bwd_count / (duration_sec + 1e-6)
        
        down_up_ratio = bwd_count / (fwd_count + 1e-6)
        avg_pkt_size = total_len_sum / (total_count + 1e-6)
        
        # Compile exact dictionary mapping to XGBoost's expected columns
        feats = {
            'Protocol': self.protocol,
            'Fwd Packet Length Max': f_max,
            'Fwd Packet Length Min': f_min,
            'Fwd Packet Length Mean': f_mean,
            'Fwd Packet Length Std': f_std,
            'Bwd Packet Length Max': b_max,
            'Bwd Packet Length Min': b_min,
            'Bwd Packet Length Mean': b_mean,
            'Bwd Packet Length Std': b_std,
            'Flow Bytes/s': flow_bytes_s,
            'Flow Packets/s': flow_pkts_s,
            'Flow IAT Mean': flow_iat_mean,
            'Flow IAT Std': flow_iat_std,
            'Flow IAT Max': flow_iat_max,
            'Flow IAT Min': flow_iat_min,
            'Fwd IAT Total': fwd_iat_tot,
            'Fwd IAT Mean': fwd_iat_mean,
            'Fwd IAT Std': fwd_iat_std,
            'Fwd IAT Max': fwd_iat_max,
            'Fwd IAT Min': fwd_iat_min,
            'Bwd IAT Total': bwd_iat_tot,
            'Bwd IAT Mean': bwd_iat_mean,
            'Bwd IAT Std': bwd_iat_std,
            'Bwd IAT Max': bwd_iat_max,
            'Bwd IAT Min': bwd_iat_min,
            'Fwd PSH Flags': 1 if self.psh_count > 0 and fwd_count > 0 else 0, # Approximation
            'Bwd PSH Flags': 1 if self.psh_count > 0 and bwd_count > 0 else 0,
            'Fwd URG Flags': 1 if self.urg_count > 0 and fwd_count > 0 else 0,
            'Bwd URG Flags': 1 if self.urg_count > 0 and bwd_count > 0 else 0,
            'Fwd Header Length': self.fwd_header_len,
            'Bwd Header Length': self.bwd_header_len,
            'Fwd Packets/s': fwd_pkts_s,
            'Bwd Packets/s': bwd_pkts_s,
            'Packet Length Min': all_min,
            'Packet Length Max': all_max,
            'Packet Length Mean': all_mean,
            'Packet Length Std': all_std,
            'Packet Length Variance': all_var,
            'FIN Flag Count': self.fin_count,
            'SYN Flag Count': self.syn_count,
            'RST Flag Count': self.rst_count,
            'PSH Flag Count': self.psh_count,
            'ACK Flag Count': self.ack_count,
            'URG Flag Count': self.urg_count,
            'CWE Flag Count': self.cwe_count,
            'ECE Flag Count': self.ece_count,
            'Down/Up Ratio': down_up_ratio,
            'Avg Packet Size': avg_pkt_size,
            'Avg Fwd Segment Size': f_mean,
            'Avg Bwd Segment Size': b_mean,
            'Fwd Avg Bytes/Bulk': 0.0,
            'Fwd Avg Packets/Bulk': 0.0,
            'Fwd Avg Bulk Rate': 0.0,
            'Bwd Avg Bytes/Bulk': 0.0,
            'Bwd Avg Packets/Bulk': 0.0,
            'Bwd Avg Bulk Rate': 0.0,
            'Subflow Fwd Packets': fwd_count,
            'Subflow Fwd Bytes': fwd_len_sum,
            'Subflow Bwd Packets': bwd_count,
            'Subflow Bwd Bytes': bwd_len_sum,
            'Init Fwd Win Bytes': self.init_fwd_win,
            'Init Bwd Win Bytes': self.init_bwd_win,
            'Fwd Act Data Packets': self.fwd_act_data_pkts,
            'Fwd Seg Size Min': 20 if self.protocol == 6 else 8, # Standard TCP/UDP header min
            'Active Mean': 0.0,
            'Active Std': 0.0,
            'Active Max': 0.0,
            'Active Min': 0.0,
            'Idle Mean': 0.0,
            'Idle Std': 0.0,
            'Idle Max': 0.0,
            'Idle Min': 0.0,
            
            # Engineered features computed inside feature_eng.py but needed here too:
            'Engineered_Packet_Rate': total_count / (duration_sec + 1e-6),
            'Engineered_Byte_Rate': total_len_sum / (duration_sec + 1e-6),
            'Engineered_Fwd_Bwd_Ratio': fwd_count / (bwd_count + 1e-6),
            
            # Non-feature metadata for tracking
            '_src_ip': self.src_ip,
            '_dst_ip': self.dst_ip,
            '_src_port': self.src_port,
            '_dst_port': self.dst_port
        }
        return feats

class LiveFlowTracker:
    def __init__(self, idle_timeout=10.0):
        self.active_flows = {}
        self.idle_timeout = idle_timeout

    def process_packet(self, packet):
        """
        Processes a Scapy packet and returns a list of expired/completed flow feature dicts
        plus the updated flow key.
        """
        if not packet.haslayer(IP):
            return None, None
            
        ip = packet[IP]
        proto = ip.proto
        
        # Only TCP and UDP for standard flows
        if proto not in [6, 17]:
            return None, None
            
        src_ip = ip.src
        dst_ip = ip.dst
        
        if packet.haslayer(TCP):
            src_port = packet[TCP].sport
            dst_port = packet[TCP].dport
        elif packet.haslayer(UDP):
            src_port = packet[UDP].sport
            dst_port = packet[UDP].dport
        else:
            return None, None
            
        fwd_key = (src_ip, src_port, dst_ip, dst_port, proto)
        bwd_key = (dst_ip, dst_port, src_ip, src_port, proto)
        
        current_time = float(packet.time)
        expired_flows = []
        
        # Check if flow key exists
        if fwd_key in self.active_flows:
            self.active_flows[fwd_key].add_packet(packet, 'fwd')
            flow_key = fwd_key
        elif bwd_key in self.active_flows:
            self.active_flows[bwd_key].add_packet(packet, 'bwd')
            flow_key = bwd_key
        else:
            # Create new flow
            new_flow = NetworkFlow(src_ip, src_port, dst_ip, dst_port, proto)
            new_flow.add_packet(packet, 'fwd')
            self.active_flows[fwd_key] = new_flow
            flow_key = fwd_key
            
        # Clean idle flows
        keys_to_remove = []
        for key, flow in self.active_flows.items():
            if current_time - flow.last_time > self.idle_timeout:
                expired_flows.append(flow.to_features())
                keys_to_remove.append(key)
                
        # Also clean TCP tear downs (FIN or RST)
        if packet.haslayer(TCP):
            flags = packet[TCP].flags
            # If FIN or RST, close this flow immediately
            if (flags & 0x01 or flags & 0x04) and flow_key in self.active_flows:
                flow = self.active_flows[flow_key]
                # Only close if it has accumulated some packets
                if len(flow.fwd_lengths) + len(flow.bwd_lengths) > 1:
                    expired_flows.append(flow.to_features())
                    keys_to_remove.append(flow_key)

        for key in keys_to_remove:
            if key in self.active_flows:
                del self.active_flows[key]
                
        return expired_flows, flow_key

import threading
import os
import pickle
import polars as pl
import xgboost as xgb
from scapy.all import sniff
from data_ingestion import load_and_apply_scaler

# The exact feature ordering expected by the XGBoost booster
FEATURE_ORDER = [
    'Protocol', 'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
    'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
    'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min',
    'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
    'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s',
    'Packet Length Min', 'Packet Length Max', 'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
    'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count',
    'CWE Flag Count', 'ECE Flag Count', 'Down/Up Ratio', 'Avg Packet Size', 'Avg Fwd Segment Size', 'Avg Bwd Segment Size',
    'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate',
    'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate',
    'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes',
    'Init Fwd Win Bytes', 'Init Bwd Win Bytes', 'Fwd Act Data Packets', 'Fwd Seg Size Min',
    'Active Mean', 'Active Std', 'Active Max', 'Active Min',
    'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min',
    'Engineered_Packet_Rate', 'Engineered_Byte_Rate', 'Engineered_Fwd_Bwd_Ratio'
]

def calculate_severity_score(prediction, confidence, X_row, iso_forest=None):
    """
    Calculates a threat severity score from 0 to 100.
    Factors in:
      - Supervised class base weight (BENIGN=0, PortScan=35, DDoS=80, Bot=90)
      - Classifier prediction confidence
      - Unsupervised Isolation Forest anomaly score
    """
    # 1. Base weights per class
    base_weights = {
        'BENIGN': 0,
        'PortScan': 35,
        'DDoS': 80,
        'Bot': 90
    }
    base_weight = base_weights.get(prediction, 70)
    
    # 2. Adjust base weight by classifier confidence
    severity = base_weight * confidence
    
    # 3. Anomaly boost if Isolation Forest is provided
    if iso_forest is not None:
        try:
            # score_samples returns raw scores (e.g. -0.8 to -0.4).
            # Lower scores (more negative) mean more anomalous.
            raw_score = iso_forest.score_samples(X_row)[0]
            # Map raw score to an anomaly intensity factor between 0.0 and 1.0.
            # Anomaly region is typically below -0.5. Normal is above -0.45.
            # We map -0.75 or below -> 1.0, -0.45 or above -> 0.0
            anomaly_intensity = min(1.0, max(0.0, (-raw_score - 0.45) / 0.3))
            
            # Predict 1 for normal, -1 for anomaly
            is_anomaly = iso_forest.predict(X_row)[0] == -1
            
            if is_anomaly:
                # Up to 20 points boost based on intensity
                severity += 20 * anomaly_intensity
                
                # Special case: if predicted BENIGN but flagged as highly anomalous,
                # we elevate it as a possible zero-day threat
                if prediction == 'BENIGN' and anomaly_intensity > 0.3:
                    severity = max(severity, 20.0 + (15.0 * anomaly_intensity))
        except Exception:
            # Fallback in case of shape/prediction mismatch
            pass
            
    # Cap score
    severity_score = min(100.0, max(0.0, float(severity)))
    return round(severity_score, 1)

def get_severity_label(score):
    """
    Returns a severity label and color scheme (background, text) for a given score.
    """
    if score <= 10.0:
        return 'Clear', 'rgba(46, 204, 113, 0.15)', '#2ecc71'
    elif score <= 40.0:
        return 'Low', 'rgba(52, 152, 219, 0.15)', '#3498db'
    elif score <= 70.0:
        return 'Medium', 'rgba(243, 156, 18, 0.2)', '#f39c12'
    elif score <= 89.0:
        return 'High', 'rgba(211, 84, 0, 0.25)', '#d35400'
    else:
        return 'Critical', 'rgba(231, 76, 60, 0.3)', '#e74c3c'

class SnifferWorker:
    def __init__(self, interface, model, le, scaler_path, iso_forest=None, mock=False):
        self.interface = interface
        self.model = model
        self.le = le
        self.scaler_path = scaler_path
        self.iso_forest = iso_forest
        self.mock = mock
        self.tracker = LiveFlowTracker(idle_timeout=5.0)
        self.classified_flows = []
        self.active_count = 0
        self.packets_processed = 0
        self.alerts_triggered = 0
        self.stop_event = threading.Event()
        self.thread = None
        self.lock = threading.Lock()

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        if self.thread:
            self.stop_event.set()
            self.thread.join(timeout=2.0)

    def _run(self):
        if self.mock:
            self._run_mock()
        else:
            self._run_scapy()

    def _run_scapy(self):
        def prn(pkt):
            if self.stop_event.is_set():
                return
            if not pkt.haslayer(IP):
                return
            with self.lock:
                self.packets_processed += 1
                expired, key = self.tracker.process_packet(pkt)
                self.active_count = len(self.tracker.active_flows)
                if expired:
                    for flow_feats in expired:
                        self._classify_flow(flow_feats)

        # Sniff in a loop with small timeout to check stop_event
        while not self.stop_event.is_set():
            try:
                sniff(iface=self.interface, prn=prn, store=0, timeout=1.0)
            except Exception as e:
                # Capture errors silently, print to stdout, and break
                print(f"Sniffer error on interface {self.interface}: {e}")
                break

    def _run_mock(self):
        import random
        from scapy.all import IP, TCP, UDP
        
        # Generator for mock packets to test the dashboard without root permissions
        while not self.stop_event.is_set():
            time.sleep(random.uniform(0.05, 0.3))
            
            proto = random.choice([6, 17])
            is_attack = random.random() < 0.20
            
            src_ip = "192.168.1.100"
            dst_ip = "10.0.0.5" if not is_attack else "10.0.0.120"
            src_port = random.randint(1024, 65535)
            # Attack types mapping simulation
            if is_attack:
                dst_port = random.choice([80, 21, 22]) # common target ports
            else:
                dst_port = random.choice([80, 53, 443])
                
            pkt = IP(src=src_ip, dst=dst_ip, proto=proto)
            if proto == 6:
                # Mock TCP
                # Attack simulation: huge packets for DDoS, small for scanning
                if is_attack and random.random() < 0.5:
                    payload = b"X" * 1400  # large packet size
                else:
                    payload = b"X" * random.randint(20, 150)
                pkt = pkt / TCP(sport=src_port, dport=dst_port, flags="S" if random.random() < 0.3 else "PA", window=8192) / payload
            else:
                # Mock UDP
                pkt = pkt / UDP(sport=src_port, dport=dst_port) / (b"U" * random.randint(10, 50))
                
            pkt.time = time.time()
            
            with self.lock:
                self.packets_processed += 1
                expired, key = self.tracker.process_packet(pkt)
                self.active_count = len(self.tracker.active_flows)
                if expired:
                    for flow_feats in expired:
                        self._classify_flow(flow_feats)

    def _classify_flow(self, flow_feats):
        # Convert dictionary to Polars DataFrame
        df_flow = pl.DataFrame([flow_feats])
        
        # Apply normalization using saved scaler params
        df_scaled = load_and_apply_scaler(df_flow, scaler_path=self.scaler_path)
        df_pd = df_scaled.to_pandas()
        
        # Reorder columns to match booster feature names exactly
        # Filter out metadata fields starting with '_'
        X = df_pd[FEATURE_ORDER]
        
        # Predict
        pred_numeric = self.model.predict(X)
        probs = self.model.predict_proba(X).max(axis=1)
        pred_label = self.le.inverse_transform(pred_numeric)[0]
        
        # Calculate severity score and label
        sev_score = calculate_severity_score(pred_label, probs[0], X, self.iso_forest)
        sev_label, _, _ = get_severity_label(sev_score)
        
        # Zero-day detection label override
        display_label = pred_label
        if pred_label == 'BENIGN' and sev_score >= 20.0:
            display_label = 'SUSPICIOUS_ANOMALY'
            
        # Track statistics
        is_threat = (display_label != "BENIGN")
        if is_threat:
            self.alerts_triggered += 1
            
        with self.lock:
            self.classified_flows.append({
                'timestamp': time.strftime("%H:%M:%S", time.localtime(time.time())),
                'src_ip': flow_feats.get('_src_ip', '192.168.1.100'),
                'dst_ip': flow_feats.get('_dst_ip', '10.0.0.5'),
                'sport': flow_feats.get('_src_port', 80),
                'dport': flow_feats.get('_dst_port', 80),
                'protocol': 'TCP' if flow_feats.get('Protocol') == 6 else 'UDP',
                'packets': int(flow_feats.get('Subflow Fwd Packets') + flow_feats.get('Subflow Bwd Packets')),
                'bytes': int(flow_feats.get('Subflow Fwd Bytes') + flow_feats.get('Subflow Bwd Bytes')),
                'prediction': display_label,
                'severity_score': sev_score,
                'severity_label': sev_label,
                'confidence': float(probs[0]),
                'raw_features': X # Keep raw features for SHAP explainability
            })
            
            # Keep buffer size reasonable
            if len(self.classified_flows) > 150:
                self.classified_flows.pop(0)

    def get_stats(self):
        with self.lock:
            return {
                'packets': self.packets_processed,
                'active': self.active_count,
                'alerts': self.alerts_triggered,
                'flows': list(self.classified_flows)
            }

