import os
import numpy as np
import tensorflow as tf
from src.config import SUBJECTS, PROCESSED_DATA_DIR
from src.evaluate import evaluate_model
from src.model import AttentionLayer
from src.train import prepare_multitask_labels

def load_subject_data(subject_id):
    X = np.load(os.path.join(PROCESSED_DATA_DIR, f"{subject_id}_X.npy"))
    y = np.load(os.path.join(PROCESSED_DATA_DIR, f"{subject_id}_y.npy"))
    return X, y

def evaluate_all():
    print("--- Evaluating All Saved Aegis Multi-Task Models ---")
    
    results = {}
    
    for subject in SUBJECTS:
        model_path = f"models/model_{subject}.keras"
        if not os.path.exists(model_path):
            continue
            
        print(f"\n--- Results for {subject} ---")
        try:
            # Load with custom AttentionLayer
            model = tf.keras.models.load_model(model_path, custom_objects={'AttentionLayer': AttentionLayer})
            X_test, y_test_raw = load_subject_data(subject)
            y_test = prepare_multitask_labels(y_test_raw)
            
            evaluate_model(model, X_test, y_test_raw) # evaluate_model handles the extraction
            
            # Internal keras evaluation
            eval_results = model.evaluate(X_test, y_test, verbose=0)
            acc_idx = model.metrics_names.index('stress_accuracy')
            acc = eval_results[acc_idx]
            results[subject] = acc
        except Exception as e:
            print(f"Failed to evaluate {subject}: {str(e)}")
        
    if results:
        print("\n--- Final Summary (Stress Accuracy) ---")
        for s, a in results.items():
            print(f"{s}: {a:.4f}")
        print(f"Mean Accuracy: {np.mean(list(results.values())):.4f}")

if __name__ == "__main__":
    evaluate_all()
