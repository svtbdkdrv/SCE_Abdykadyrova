import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_model(y_test, predictions, model_name="Model"):
    """
    Evaluate a model and print accuracy and classification report.
    
    Parameters:
        y_test: true labels
        predictions: predicted labels
        model_name: name of the model (for printing)
    
    Returns:
        accuracy score
    """
    accuracy = accuracy_score(y_test, predictions)
    
    print("=" * 30)
    print(f"{model_name} Accuracy: {accuracy:.2%}")
    print("=" * 30)
    print(f"\nDetailed Report ({model_name}):")
    print(classification_report(y_test, predictions, zero_division=0))
    
    return accuracy


def get_confusion_matrix(y_test, predictions, normalize=True):
    """
    Compute confusion matrix.
    
    Parameters:
        y_test: true labels
        predictions: predicted labels
        normalize: if True, normalize by row (recall), i.e. by the true label. Each
            row then shows recall: "of all real examples of this class, what
            fraction was predicted as each class". This is NOT the same as
            normalizing by predicted label (precision, by column).
    
    Returns:
        confusion matrix as numpy array
    """
    cm = confusion_matrix(y_test, predictions)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm = cm.astype(float) / row_sums
    
    return cm