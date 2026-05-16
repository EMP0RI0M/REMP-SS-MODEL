import os
import pickle
import numpy as np
from src.config import RAW_DATA_DIR

class WESADDataLoader:
    def __init__(self, subject_id):
        self.subject_id = subject_id
        self.file_path = os.path.join(RAW_DATA_DIR, subject_id, f"{subject_id}.pkl")
        self.data = None

    def load_data(self):
        """Loads the pickle file for the subject."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Data for {self.subject_id} not found at {self.file_path}")
        
        with open(self.file_path, 'rb') as f:
            # Using latin1 encoding as the pickles are often saved with Python 2 compatibility
            self.data = pickle.load(f, encoding='latin1')
        return self.data

    def get_wrist_data(self):
        """Extracts Empatica E4 wrist data and labels."""
        if self.data is None:
            self.load_data()
            
        wrist_data = self.data['signal']['wrist']
        labels = self.data['label']
        
        return {
            'ACC': wrist_data['ACC'],
            'BVP': wrist_data['BVP'],
            'EDA': wrist_data['EDA'],
            'TEMP': wrist_data['TEMP'],
            'labels': labels
        }

if __name__ == "__main__":
    # Test loader (will fail if data is not present)
    try:
        loader = WESADDataLoader("S2")
        data = loader.get_wrist_data()
        print(f"Loaded data for S2. Shapes: ACC {data['ACC'].shape}, Labels {data['labels'].shape}")
    except Exception as e:
        print(f"Test failed: {e}")
