import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg') 
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from src.config import LABEL_MAP

def plot_confusion_matrix(y_true, y_pred, classes, output_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Security-Focused Confusion Matrix\n(Critical: Stress predicted as Baseline/Amusement)')
    plt.ylabel('Actual State')
    plt.xlabel('Predicted State')
    
    if len(classes) > 1:
        plt.annotate('CRITICAL FAIL\n(False Negative)', xy=(0.5, 1.5), xycoords='data', color='red', fontweight='bold', ha='center')
        plt.annotate('SAFE FAIL\n(False Positive)', xy=(1.5, 0.5), xycoords='data', color='orange', fontweight='bold', ha='center')

    if output_path:
        dir_name = os.path.dirname(output_path)
        if dir_name and not os.path.exists(dir_name): os.makedirs(dir_name)
        plt.savefig(output_path)
    plt.close()

def plot_roc_curves(y_true_bin, y_score, classes, output_path=None):
    plt.figure(figsize=(10, 8))
    for i in range(len(classes)):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'ROC curve of {classes[i]} (area = {roc_auc:0.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    if output_path: plt.savefig(output_path)
    plt.close()

def calculate_emotional_risk(probabilities):
    # Assuming class order: 0: Baseline, 1: Stress, 2: Amusement
    prob_stress = probabilities[1]
    risk_score = prob_stress * 100
    return np.round(risk_score, 2)

def evaluate_model(model, X_test, y_test, classes=['Baseline', 'Stress', 'Amusement']):
    print("\n--- Running Security-Focused Evaluation (Multi-Task Extraction) ---")
    
    # Predictions - returns [stress, emotion, anomaly, fatigue]
    predictions = model.predict(X_test)
    y_score = predictions[0] # Stress head
    y_pred = np.argmax(y_score, axis=1)
    
    # 1. Classification Report
    print("\nClassification Report (Stress Head):")
    print(classification_report(y_test, y_pred, target_names=classes))
    
    # 2. Confusion Matrix
    plot_confusion_matrix(y_test, y_pred, classes, output_path='reports/confusion_matrix.png')
    
    # 3. ROC Curves
    y_test_bin = np.eye(len(classes))[y_test]
    plot_roc_curves(y_test_bin, y_score, classes, output_path='reports/roc_curves.png')
    
    # 4. Multi-Task Summary
    print("\nMulti-Task Insights (First 5 samples):")
    for i in range(min(5, len(X_test))):
        stress_prob = y_score[i][1] * 100
        emotion_pred = np.argmax(predictions[1][i])
        emo_map = {0: 'Calm', 1: 'Happy', 2: 'Fear', 3: 'Sad'}
        anomaly_score = predictions[2][i][0]
        print(f"Sample {i}: Stress: {stress_prob:.1f}% | Emotion: {emo_map.get(emotion_pred)} | Anomaly: {anomaly_score:.3f}")

if __name__ == "__main__":
    print("Evaluation module loaded.")
