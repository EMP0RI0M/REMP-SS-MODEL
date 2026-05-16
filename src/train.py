import os
import numpy as np
import tensorflow as tf
import sys
import gc
from src.config import SUBJECTS, PROCESSED_DATA_DIR
from src.model import build_aegis_multitask_model

class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8', buffering=1)
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()

class LiveLoggingCallback(tf.keras.callbacks.Callback):
    def on_batch_end(self, batch, logs=None):
        if logs:
            s_recall = logs.get('stress_stress_recall', 0)
            s_acc = logs.get('stress_accuracy', 0)
            print(f"\n[SECURITY_UPDATE] Batch {batch} | STRESS_RECALL: {s_recall:.4f} | STRESS_ACC: {s_acc:.4f}")
            sys.stdout.flush()

def load_subject_data(subject_id):
    X = np.load(os.path.join(PROCESSED_DATA_DIR, f"{subject_id}_X.npy")).astype(np.float32)
    y = np.load(os.path.join(PROCESSED_DATA_DIR, f"{subject_id}_y.npy")).astype(np.int32)
    return X, y

def prepare_multitask_labels(y):
    stress = y
    emotion = np.zeros_like(y)
    emotion[y == 0] = 0; emotion[y == 1] = 2; emotion[y == 2] = 1
    anomaly = (y == 1).astype(np.float32)
    fatigue = np.zeros_like(y, dtype=np.float32)
    fatigue[y == 0] = 0.1; fatigue[y == 1] = 0.6; fatigue[y == 2] = 0.3
    return {'stress': stress, 'emotion': emotion, 'anomaly': anomaly, 'fatigue': fatigue}

def train_loso():
    sys.stdout = Logger("live_training_log.txt")
    all_accuracies = []
    
    for i, test_subject in enumerate(SUBJECTS):
        # Memory Reset
        tf.keras.backend.clear_session()
        gc.collect()
        
        print(f"\n--- LOSO Fold {i+1}/{len(SUBJECTS)}: Testing on {test_subject} ---")
        train_subjects = [s for s in SUBJECTS if s != test_subject]
        X_train_list, y_train_list = [], []
        
        for s in train_subjects:
            try:
                X_s, y_s = load_subject_data(s)
                X_train_list.append(X_s); y_train_list.append(y_s)
            except: continue
                
        if not X_train_list: continue
            
        X_train = np.concatenate(X_train_list).astype(np.float32)
        y_train_raw = np.concatenate(y_train_list)
        try: X_test, y_test_raw = load_subject_data(test_subject)
        except: continue

        y_train = prepare_multitask_labels(y_train_raw)
        y_test = prepare_multitask_labels(y_test_raw)

        print("\n" + "="*50)
        print("AEGIS SOC GUARDIAN INITIALIZED [RECALL-FIRST]")
        print("="*50 + "\n")

        model = build_aegis_multitask_model((X_train.shape[1], X_train.shape[2]))
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss={'stress': 'sparse_categorical_crossentropy', 'emotion': 'sparse_categorical_crossentropy', 'anomaly': 'mse', 'fatigue': 'mse'},
            metrics={'stress': ['accuracy', tf.keras.metrics.Recall(class_id=1, name='stress_recall')], 'emotion': ['accuracy']},
            loss_weights={'stress': 3.0, 'emotion': 0.5, 'anomaly': 1.0, 'fatigue': 0.5}
        )

        model.fit(
            X_train, y_train,
            epochs=20, batch_size=32,
            validation_split=0.1,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(monitor='val_stress_stress_recall', mode='max', patience=5, restore_best_weights=True),
                LiveLoggingCallback()
            ],
            verbose=1
        )

        results = model.evaluate(X_test, y_test, verbose=0)
        acc = results[model.metrics_names.index('stress_accuracy')]
        print(f"Stress Accuracy for {test_subject}: {acc:.4f}")
        all_accuracies.append(acc)
        if not os.path.exists("models"): os.makedirs("models")
        model.save(f"models/model_{test_subject}.keras")

    print(f"\nMean LOSO Accuracy: {np.mean(all_accuracies):.4f}")

if __name__ == "__main__":
    train_loso()
