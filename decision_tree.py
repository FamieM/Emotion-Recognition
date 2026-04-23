"""
================================================================
FILE 2b — DECISION TREE CLASSIFIER
================================================================
- Loads preprocessed data from processed_data/
- Trains Decision Tree model
- Shows accuracy, precision, recall, F1
- Shows confusion matrix + tree visualisation
- Saves model and results for comparison later

RUN:
    python decision_tree.py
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
from sklearn.tree import DecisionTreeClassifier, plot_tree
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
    print("DECISION TREE CLASSIFIER")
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
    model = DecisionTreeClassifier(max_depth=15, random_state=RANDOM_STATE)
    model.fit(X_train_sc, y_train)

    print(f"\n  Tree depth       : {model.get_depth()}")
    print(f"  Number of leaves : {model.get_n_leaves()}")

    # ── Cross validation ─────────────────────────────────────────
    cv = cross_val_score(model, X_train_sc, y_train, cv=5)
    print(f"  CV scores : {np.round(cv,3)}  mean = {cv.mean():.4f}")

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
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title("Decision Tree — Raw counts")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title("Decision Tree — Normalised")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")

    plt.suptitle("Confusion Matrix — Decision Tree", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_PATH}/dt_confusion_matrix.png", dpi=150)
    plt.show()
    print(f"  Saved → {RESULTS_PATH}/dt_confusion_matrix.png")

    # ── Tree Visualisation ───────────────────────────────────────
    plt.figure(figsize=(20, 10))
    plot_tree(model, max_depth=3, filled=True, rounded=True,
              class_names=labels, fontsize=7)
    plt.title("Decision Tree Visualisation (showing depth=3)", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_PATH}/dt_tree_viz.png", dpi=150)
    plt.show()
    print(f"  Saved → {RESULTS_PATH}/dt_tree_viz.png")

    # ── Feature Importance ───────────────────────────────────────
    importances = model.feature_importances_
    top_idx     = np.argsort(importances)[-20:]
    plt.figure(figsize=(10, 6))
    plt.barh(range(20), importances[top_idx], color='#27ae60')
    plt.yticks(range(20), [f'Feature {i}' for i in top_idx])
    plt.xlabel('Importance')
    plt.title('Decision Tree — Top 20 Feature Importances', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{RESULTS_PATH}/dt_feature_importance.png", dpi=150)
    plt.show()
    print(f"  Saved → {RESULTS_PATH}/dt_feature_importance.png")

    # ── Save model + results ─────────────────────────────────────
    with open(f"{MODELS_PATH}/decision_tree.pkl", "wb") as f:
        pickle.dump(model, f)

    results = {
        "model_name": "Decision Tree",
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
    with open(f"{MODELS_PATH}/decision_tree_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print(f"  Model   saved → {MODELS_PATH}/decision_tree.pkl")
    print(f"  Results saved → {MODELS_PATH}/decision_tree_results.pkl")
    print("\n Decision Tree done. Run Random Forest next.")


if __name__ == "__main__":
    main()
