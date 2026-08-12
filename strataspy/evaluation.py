import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ORIGINAL_LABELS = np.array([1, 2, 3, 4])

def evaluate_model(y_test, predictions, model_name="Model"):
    accuracy = accuracy_score(y_test, predictions)

    print("=" * 30)
    print(f"{model_name} Accuracy: {accuracy:.2%}")
    print("=" * 30)
    print(f"\nDetailed Report ({model_name}):")
    print(classification_report(y_test, predictions, zero_division=0))

    return accuracy


def get_confusion_matrix(y_test, predictions, normalize=True, labels=None):
    """Compute confusion matrix."""

    if labels is None:
        labels = ORIGINAL_LABELS

    cm = confusion_matrix(y_test, predictions, labels=labels)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm = cm.astype(float) / row_sums

    return cm