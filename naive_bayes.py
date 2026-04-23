"""
================================================================
 NAIVE BAYES CLASSIFIER
================================================================
- Loads preprocessed data from processed_data/
- Trains Gaussian Naive Bayes model
- Shows accuracy, precision, recall, F1
- Shows confusion matrix
- Saves model and results for comparison later

RUN:
    python naive_bayes.py
================================================================
"""

import pickle
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

warnings.filterwarnings("ignore")

PROCESSED_PATH = "processed_data"
RESULTS_PATH   = "results"
MODELS_PATH    = "models"
RANDOM_STATE   = 42
TEST_SIZE      = 0.2

Path(RESULTS_PATH).mkdir(exist_ok=True)
Path(MODELS_PATH).mkdir(exist_ok=True)


def load_data():
    X = np.load(f"{PROCESSED_PATH}/X.npy")
    y = np.load(f"{PROCESSED_PATH}/y.npy")
    with open(f"{PROCESSED_PATH}/label_mapping.pkl", "rb") as f:
        label_mapping = pickle.load(f)
    return X, y, label_mapping


def main():
    print("\n" + "="*60)
    print(" NAIVE BAYES CLASSIFIER")
    print("="*60)

    X, y, label_mapping = load_data()
    labels = [label_mapping[i] for i in sorted(label_mapping.keys())]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Train ────────────────────────────────────────────────────
    model = GaussianNB()
    model.fit(X_train_sc, y_train)

    # ── Cross validation ─────────────────────────────────────────
    cv = cross_val_score(model, X_train_sc, y_train, cv=5)
    print(f"\n  CV scores : {np.round(cv,3)}  mean = {cv.mean():.4f}")

    # ── Metrics ──────────────────────────────────────────────────
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f"\n  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=labels, zero_division=0))

    # ── Confusion Matrix ─────────────────────────────────────────
    cm      = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("Naive Bayes — Raw counts")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title("Naive Bayes — Normalised")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")

    plt.suptitle("Confusion Matrix — Naive Bayes", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_PATH}/nb_confusion_matrix.png", dpi=150)
    plt.show()
    print(f"  Saved → {RESULTS_PATH}/nb_confusion_matrix.png")

    # ── Save model + results ─────────────────────────────────────
    with open(f"{MODELS_PATH}/naive_bayes.pkl", "wb") as f:
        pickle.dump(model, f)

    results = {
        "model_name": "Naive Bayes",
        "accuracy":   acc,
        "precision":  prec,
        "recall":     rec,
        "f1":         f1,
        "cv_mean":    cv.mean(),
        "y_test":     y_test,
        "y_pred":     y_pred,
        "y_prob":     y_prob,
        "cm":         cm,
    }
    with open(f"{MODELS_PATH}/naive_bayes_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print(f"  Model   saved → {MODELS_PATH}/naive_bayes.pkl")
    print(f"  Results saved → {MODELS_PATH}/naive_bayes_results.pkl")
    print("\n Naive Bayes done. Run svm.py next.")


if __name__ == "__main__":
    main()
