import os
import numpy as np
from src.config import PROCESSED_DATA_DIR, SUBJECTS

def check_processed_data():
    print(f"Checking processed data in: {PROCESSED_DATA_DIR}")
    
    if not os.path.exists(PROCESSED_DATA_DIR):
        print(f"[ERROR] Processed data directory not found: {PROCESSED_DATA_DIR}")
        return False
        
    missing = []
    found = []
    
    for s in SUBJECTS:
        x_path = os.path.join(PROCESSED_DATA_DIR, f"{s}_X.npy")
        y_path = os.path.join(PROCESSED_DATA_DIR, f"{s}_y.npy")
        
        if os.path.exists(x_path) and os.path.exists(y_path):
            X = np.load(x_path)
            y = np.load(y_path)
            print(f"Subject {s}: X {X.shape}, y {y.shape}")
            found.append(s)
        else:
            missing.append(s)
            
    print(f"\nSummary:")
    print(f"- Processed found: {len(found)}")
    print(f"- Processed missing: {len(missing)}")
    
    return len(missing) == 0

if __name__ == "__main__":
    check_processed_data()
