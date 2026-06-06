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
    print(classification_report(y_test, predictions))
    
    return accuracy


def get_confusion_matrix(y_test, predictions, normalize=True):
    """
    Compute confusion matrix.
    
    Parameters:
        y_test: true labels
        predictions: predicted labels
        normalize: if True, normalize by row (recall)
    
    Returns:
        confusion matrix as numpy array
    """
    cm = confusion_matrix(y_test, predictions)
    
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    
    return cm