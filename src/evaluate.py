"""Test-set metrics and plots."""
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize


def evaluate_model(model, X_test, y_test, name, class_names, figures_dir):
    """Print the scores, save the confusion matrix and ROC curves, return a summary row."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1": f1_score(y_test, y_pred, average="macro"),
        "AUC": roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"),
    }
    print(f"\n{name}")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    fig, (ax_cm, ax_roc) = plt.subplots(1, 2, figsize=(13, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=class_names, cmap="Blues", colorbar=False, ax=ax_cm
    )
    ax_cm.set_title(f"{name} - Confusion Matrix")

    # one-vs-rest: each class in turn is the positive class
    y_test_bin = label_binarize(y_test, classes=range(len(class_names)))
    for i, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        auc = roc_auc_score(y_test_bin[:, i], y_prob[:, i])
        ax_roc.plot(fpr, tpr, label=f"{class_name} (AUC = {auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--")
    ax_roc.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"{name} - ROC Curves")
    ax_roc.legend()

    file_name = name.lower().replace("(", "").replace(")", "").replace(" ", "_")
    save_figure(fig, figures_dir / f"{file_name}.png")
    return row


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
