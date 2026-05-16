import os
from src.config import RAW_DATA_DIR, SUBJECTS

def check_wesad_structure():
    print(f"Checking WESAD data structure in: {RAW_DATA_DIR}")
    
    if not os.path.exists(RAW_DATA_DIR):
        print(f"[ERROR] Raw data directory not found: {RAW_DATA_DIR}")
        print("Please create it and download the WESAD dataset.")
        return False
    
    missing_subjects = []
    found_subjects = []
    
    for s in SUBJECTS:
        subject_path = os.path.join(RAW_DATA_DIR, s)
        pkl_path = os.path.join(subject_path, f"{s}.pkl")
        
        if not os.path.exists(subject_path):
            missing_subjects.append(s)
        elif not os.path.exists(pkl_path):
            print(f"[WARNING] Folder for {s} exists, but {s}.pkl is missing!")
            missing_subjects.append(s)
        else:
            found_subjects.append(s)
            
    print(f"\nSummary:")
    print(f"- Subjects found: {len(found_subjects)} ({', '.join(found_subjects)})")
    print(f"- Subjects missing: {len(missing_subjects)}")
    
    if missing_subjects:
        print("\n[TIP] Download WESAD from UCI ML Repository and extract so that each Sxx folder is inside data/raw/")
        return False
    
    print("\n[SUCCESS] All subject data verified. You are ready to run 'python -m src.prepare_data'!")
    return True

if __name__ == "__main__":
    check_wesad_structure()
