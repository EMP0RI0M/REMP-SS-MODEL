import os
import numpy as np
import zipfile
import shutil
from src.config import SUBJECTS, PROCESSED_DATA_DIR, DATA_DIR, RAW_DATA_DIR
from src.data_loader import WESADDataLoader
from src.preprocess import preprocess_subject_data

def main():
    if not os.path.exists(PROCESSED_DATA_DIR):
        os.makedirs(PROCESSED_DATA_DIR)
    
    if not os.path.exists(RAW_DATA_DIR):
        os.makedirs(RAW_DATA_DIR)

    zip_path = os.path.join(DATA_DIR, "WESAD.zip")
    if not os.path.exists(zip_path):
        print(f"Error: {zip_path} not found!")
        return

    print(f"Opening {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Get all file names in zip
        all_files = z.namelist()
        
        for subject in SUBJECTS:
            print(f"\n--- Processing {subject} ---")
            
            # The structure in zip is WESAD/S2/S2.pkl
            pkl_entry = [f for f in all_files if f.endswith(f"{subject}.pkl") and f"{subject}/" in f]
            
            if not pkl_entry:
                print(f"No .pkl file found for {subject} in zip. Skipping.")
                continue
                
            pkl_entry = pkl_entry[0]
            print(f"Extracting {pkl_entry}...")
            
            # Extract to RAW_DATA_DIR
            z.extract(pkl_entry, RAW_DATA_DIR)
            
            # Move to the expected location: RAW_DATA_DIR/subject/subject.pkl
            extracted_full_path = os.path.join(RAW_DATA_DIR, pkl_entry)
            target_dir = os.path.join(RAW_DATA_DIR, subject)
            target_file = os.path.join(target_dir, f"{subject}.pkl")
            
            if not os.path.exists(target_dir):
                os.makedirs(target_dir)
            
            if os.path.abspath(extracted_full_path) != os.path.abspath(target_file):
                if os.path.exists(target_file):
                    os.remove(target_file)
                shutil.move(extracted_full_path, target_file)
            
            try:
                loader = WESADDataLoader(subject)
                raw_data = loader.get_wrist_data()
                X, y = preprocess_subject_data(raw_data)
                
                np.save(os.path.join(PROCESSED_DATA_DIR, f"{subject}_X.npy"), X)
                np.save(os.path.join(PROCESSED_DATA_DIR, f"{subject}_y.npy"), y)
                print(f"Successfully processed {subject}: X {X.shape}, y {y.shape}")
            except Exception as e:
                print(f"Error processing {subject}: {e}")
            finally:
                # Clean up raw data to save space
                print(f"Cleaning up raw data for {subject}...")
                if os.path.exists(target_dir):
                    shutil.rmtree(target_dir)
                # Also clean up the intermediate WESAD folder if it exists
                wesad_root = os.path.join(RAW_DATA_DIR, "WESAD")
                if os.path.exists(wesad_root):
                    shutil.rmtree(wesad_root)

    print("\nData preparation complete!")

if __name__ == "__main__":
    main()

