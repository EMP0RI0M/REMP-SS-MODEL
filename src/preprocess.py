import numpy as np
import pandas as pd
from scipy import signal
from sklearn.preprocessing import StandardScaler
from src.config import FS_ACC, FS_BVP, FS_EDA, FS_TEMP, FS_TARGET, WINDOW_SIZE, WINDOW_SHIFT, LABEL_MAP

def resample_signal(data, fs_old, fs_new):
    """Resamples signal from fs_old to fs_new."""
    if fs_old == fs_new:
        return data
    
    num_samples = int(len(data) * fs_new / fs_old)
    resampled_data = signal.resample(data, num_samples)
    return resampled_data

def preprocess_subject_data(raw_data):
    """
    Main preprocessing pipeline for a single subject.
    1. Resample all signals to 32Hz.
    2. Synchronize and merge into a single dataframe.
    3. Filter labels and map them.
    4. Normalize signals.
    5. Create windows.
    """
    # 1. Resample
    acc = resample_signal(raw_data['ACC'], FS_ACC, FS_TARGET)
    bvp = resample_signal(raw_data['BVP'], FS_BVP, FS_TARGET)
    eda = resample_signal(raw_data['EDA'], FS_EDA, FS_TARGET)
    temp = resample_signal(raw_data['TEMP'], FS_TEMP, FS_TARGET)
    
    # Labels are usually at 700Hz (Chest rate), we need to downsample them to 32Hz
    # In WESAD, labels are provided as a single array matching the chest signal length.
    # The E4 data is already synchronized in time, but we need to match indices.
    labels = resample_signal(raw_data['labels'], 700, FS_TARGET)
    # Use rounding/nearest neighbor for labels since they are categorical
    labels = np.round(labels).astype(int)

    # 2. Synchronize (Ensure all have the same length)
    min_len = min(len(acc), len(bvp), len(eda), len(temp), len(labels))
    acc, bvp, eda, temp, labels = acc[:min_len], bvp[:min_len], eda[:min_len], temp[:min_len], labels[:min_len]

    # Combine ACC (3D) and others
    features = np.column_stack([acc, bvp, eda, temp]) # Shape: (N, 6) -> ACC_x, ACC_y, ACC_z, BVP, EDA, TEMP

    # 3. Filter and Map Labels
    mask = np.isin(labels, list(LABEL_MAP.keys()))
    features = features[mask]
    labels = labels[mask]
    
    # Map labels to 0, 1, 2
    mapped_labels = np.array([LABEL_MAP[l] for l in labels])

    # 4. Normalize (Subject-specific)
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    # 5. Windowing
    X, y = [], []
    samples_per_window = FS_TARGET * WINDOW_SIZE
    samples_per_shift = FS_TARGET * WINDOW_SHIFT
    
    for i in range(0, len(features) - samples_per_window, samples_per_shift):
        window = features[i : i + samples_per_window]
        # Label for the window is the most frequent label in that window (mode)
        window_labels = mapped_labels[i : i + samples_per_window]
        (unique, counts) = np.unique(window_labels, return_counts=True)
        label = unique[np.argmax(counts)]
        
        X.append(window)
        y.append(label)

    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("Preprocess module loaded. FS_TARGET:", FS_TARGET)
