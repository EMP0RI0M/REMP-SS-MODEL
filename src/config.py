import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Sampling Rates (Original)
FS_ACC = 32
FS_BVP = 64
FS_EDA = 4
FS_TEMP = 4

# Target Sampling Rate for Resampling
FS_TARGET = 32

# Windowing
WINDOW_SIZE = 60  # seconds
WINDOW_SHIFT = 30  # seconds (50% overlap)

# Labels
LABEL_MAP = {
    1: 0,  # Baseline -> Class 0
    2: 1,  # Stress -> Class 1
    3: 2   # Amusement -> Class 2
}

# Subjects
SUBJECTS = [f"S{i}" for i in range(2, 18) if i != 12] # S12 is often missing or problematic in WESAD
