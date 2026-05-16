import numpy as np

def extract_window_stats(window_data, feature_names=['ACC_x', 'ACC_y', 'ACC_z', 'BVP', 'EDA', 'TEMP']):
    """
    Extracts statistical features from a 60-second window to provide
    explainability for the CNN's decision.
    
    window_data: shape (1920, 6)
    """
    stats = {}
    
    for i, name in enumerate(feature_names):
        signal = window_data[:, i]
        stats[f"{name}_mean"] = float(np.mean(signal))
        stats[f"{name}_std"] = float(np.std(signal))
        stats[f"{name}_max"] = float(np.max(signal))
        stats[f"{name}_min"] = float(np.min(signal))
        
        # Simple peak detection: count samples significantly above mean
        threshold = np.mean(signal) + 1.5 * np.std(signal)
        stats[f"{name}_peaks"] = int(np.sum(signal > threshold))
        
        # Simple trend: difference between last 10s and first 10s
        ten_sec_samples = 32 * 10
        trend = np.mean(signal[-ten_sec_samples:]) - np.mean(signal[:ten_sec_samples])
        stats[f"{name}_trend"] = float(trend)
        
    return stats

def get_explanation(stats, prediction_prob, threshold=0.7):
    """
    Generates a human-readable explanation based on statistical anomalies.
    """
    explanation = []
    if prediction_prob > threshold:
        explanation.append(f"High Stress Probability ({prediction_prob*100:.1f}%) detected.")
        
        # Heuristic rules for explanation (to be refined with SHAP/LIME later)
        if stats['EDA_trend'] > 0:
            explanation.append("Rising Electrodermal Activity (GSR) indicates physiological arousal.")
        if stats['TEMP_trend'] < 0:
            explanation.append("Slight drop in skin temperature detected, consistent with stress response.")
        if stats['BVP_std'] > 1.5: # Example threshold
            explanation.append("Increased heart rate variability/turbulence observed.")
            
    else:
        explanation.append("Physiological signals remain within normal baseline parameters.")
        
    return " ".join(explanation)

if __name__ == "__main__":
    print("Explainability module loaded.")
