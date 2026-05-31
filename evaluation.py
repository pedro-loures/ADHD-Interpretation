from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ClassificationMetrics:
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    specificity: float
    f1: float
    accuracy: float
    support_positive: int
    support_negative: int

    def to_dict(self):
        return asdict(self)


def compute_classification_metrics(y_true, y_pred) -> ClassificationMetrics:
    """Compute confusion-matrix-based classification metrics for binary ADHD prediction."""
    precision, recall, fscore, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return ClassificationMetrics(
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        tn=int(tn),
        precision=float(precision[1]),
        recall=float(recall[1]),
        specificity=float(recall[0]),
        f1=float(fscore[1]),
        accuracy=float(accuracy_score(y_true, y_pred)),
        support_positive=int(support[1]),
        support_negative=int(support[0]),
    )


def print_classification_metrics(metrics: ClassificationMetrics, header: str = ""):
    if header:
        print(header)
    print("         pos | neg")
    print("pred_pos: %02d | %02d" % (metrics.tp, metrics.fp))
    print("pred_neg: %02d | %02d" % (metrics.fn, metrics.tn))
    print("Accuracy: %.2f" % metrics.accuracy)
    print("Support: positive - %d, negative - %d" % (metrics.support_positive, metrics.support_negative))
    print("PPV (Precision) | Sensibilidade (Recall) |  Especificidade (Specificity)  | F1")
    print(
        "      %.2f      |          %.2f          |              %.2f              | %.2f"
        % (metrics.precision, metrics.recall, metrics.specificity, metrics.f1)
    )


def confusion_matrix_dataframe(metrics: ClassificationMetrics):
    import pandas as pd

    return pd.DataFrame(
        [[metrics.tp, metrics.fp], [metrics.fn, metrics.tn]],
        index=["pred_pos", "pred_neg"],
        columns=["pos", "neg"],
    )


def plot_roc_curve(model, X_test, y_test, save_path=None, label="EBM") -> float:
    """Plot ROC curve and return ROC-AUC."""
    y_probs = model.predict_proba(X_test)[:, 1]
    y_true = np.asarray(y_test)
    if set(np.unique(y_true)) == {1, 2}:
        y_true = y_true - 1
    roc_auc = roc_auc_score(y_true, y_probs)

    ns_probs = [0] * len(y_true)
    ns_fpr, ns_tpr, _ = roc_curve(y_true, ns_probs)
    lr_fpr, lr_tpr, _ = roc_curve(y_true, y_probs)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ns_fpr, ns_tpr, linestyle="--", label="No Skill")
    ax.plot(lr_fpr, lr_tpr, marker=".", label=label)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.set_title(f"ROC AUC = {roc_auc:.3f}")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    print(f"{label}: ROC AUC={roc_auc:.3f}")
    return float(roc_auc)


def plot_pr_curve(model, X_test, y_test, save_path=None, label="EBM") -> float:
    """Plot precision-recall curve and return PR-AUC."""
    y_probs = model.predict_proba(X_test)[:, 1]
    yhat = model.predict(X_test)
    y_true = np.asarray(y_test)
    if set(np.unique(y_true)) == {1, 2}:
        y_true = y_true - 1
        yhat = np.where(yhat == 2, 1, yhat)

    lr_precision, lr_recall, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(lr_recall, lr_precision)
    f1 = f1_score(y_true, yhat, zero_division=0)

    no_skill = y_true.sum() / len(y_true)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([0, 1], [no_skill, no_skill], linestyle="--", label="No Skill")
    ax.plot(lr_recall, lr_precision, marker=".", label=label)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.set_title(f"PR AUC = {pr_auc:.3f}, F1 = {f1:.3f}")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    print(f"{label}: f1={f1:.3f} pr_auc={pr_auc:.3f}")
    return float(pr_auc)


def bootstrap_f1(predictions, y_test, n_iterations=100, seed=None) -> np.ndarray:
    """Bootstrap resampling of F1 score for the positive class."""
    rng = np.random.default_rng(seed)
    stats = []
    y_arr = np.asarray(y_test)
    index = np.arange(len(predictions))
    for _ in range(n_iterations):
        index_boot = rng.choice(index, replace=True, size=len(predictions))
        f1 = f1_score(
            y_arr[index_boot],
            predictions[index_boot],
            average="binary",
            pos_label=1,
            zero_division=0,
        )
        stats.append(f1)
    return np.array(stats)


# Backward-compatible aliases used by interpration_snap_only.ipynb
def my_roc_curve(model, X_train, X_test, y_train, y_test, save_path=None):
    return plot_roc_curve(model, X_test, y_test, save_path=save_path)


def my_precision_recall_curve(model, X_train, X_test, y_train, y_test, save_path=None):
    return plot_pr_curve(model, X_test, y_test, save_path=save_path)
