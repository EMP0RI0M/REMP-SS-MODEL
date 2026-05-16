import os
import pickle
import numpy as np
from src.config import PROCESSED_DATA_DIR

def export_deployment_assets(model, scaler, subject_id="final"):
    """
    Exports the trained model and the scaler for production use.
    These files will be loaded by the FastAPI backend.
    """
    export_dir = "exports"
    if not os.path.exists(export_dir):
        os.makedirs(export_dir)
        
    # 1. Save Model
    model_path = os.path.join(export_dir, f"cnn_stress_model_{subject_id}.h5")
    model.save(model_path)
    print(f"Model exported to {model_path}")
    
    # 2. Save Scaler
    scaler_path = os.path.join(export_dir, f"scaler_{subject_id}.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler exported to {scaler_path}")
    
    # 3. Save some metadata
    metadata = {
        "fs_target": 32,
        "window_size": 60,
        "classes": ["Baseline", "Stress", "Amusement"],
        "input_shape": model.input_shape
    }
    metadata_path = os.path.join(export_dir, "metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
        
    print("Deployment assets ready for Layer 6 hand-off.")

if __name__ == "__main__":
    print("Export utility loaded.")
