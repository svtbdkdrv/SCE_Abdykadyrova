import numpy as np

from strataspy.evaluation import evaluate_model, get_confusion_matrix


def test_evaluate_model_returns_accuracy():
    y_test = np.array([1, 2, 1, 2, 1])
    predictions = np.array([1, 2, 1, 1, 1])

    accuracy = evaluate_model(y_test, predictions, model_name="Test Model")

    assert accuracy == 4 / 5


def test_evaluate_model_perfect_predictions():
    y_test = np.array([1, 2, 3])
    predictions = np.array([1, 2, 3])

    accuracy = evaluate_model(y_test, predictions)

    assert accuracy == 1.0


def test_get_confusion_matrix_normalized_rows_sum_to_one():
    y_test = np.array([1, 1, 2, 2, 2])
    predictions = np.array([1, 2, 2, 2, 1])

    cm = get_confusion_matrix(y_test, predictions, normalize=True)

    row_sums = cm.sum(axis=1)
    non_empty = row_sums > 0
    np.testing.assert_allclose(row_sums[non_empty], np.ones_like(row_sums[non_empty]))


def test_get_confusion_matrix_unnormalized_matches_counts():
    y_test = np.array([1, 1, 2, 2, 2])
    predictions = np.array([1, 1, 2, 2, 1])

    cm = get_confusion_matrix(y_test, predictions, normalize=False)

    # 2 true "1"s, both predicted correctly; 3 true "2"s, 2 correct, 1 predicted as "1"
    assert cm.sum() == 5


def test_get_confusion_matrix_handles_missing_class_without_error():
    """A class with zero true examples in y_test should not cause division by zero."""

    y_test = np.array([1, 1, 1])
    predictions = np.array([1, 1, 1])

    # Should not raise, even though class "2" never appears
    cm = get_confusion_matrix(y_test, predictions, normalize=True)

    assert not np.isnan(cm).any()


def test_get_confusion_matrix_correct_shape_with_all_labels():
    """Confusion matrix should be 4x4 for all Zenodo facies classes."""
    y_test = np.array([1, 2, 3, 4, 1, 2, 3, 4])
    predictions = np.array([1, 2, 3, 4, 1, 1, 3, 4])

    cm = get_confusion_matrix(y_test, predictions, normalize=False)

    assert cm.shape == (4, 4)


def test_get_confusion_matrix_custom_labels():
    """Should allow passing custom labels."""
    y_test = np.array([10, 20, 10])
    predictions = np.array([10, 20, 20])

    cm = get_confusion_matrix(y_test, predictions, labels=[10, 20], normalize=False)

    assert cm.shape == (2, 2)


def test_get_confusion_matrix_normalization_prevents_division_by_zero():
    """Should set zero row sums to 1 to prevent division by zero."""
    y_test = np.array([1, 1, 1])  # Only class 1
    predictions = np.array([1, 1, 1])

    cm = get_confusion_matrix(y_test, predictions, normalize=True)

    # Should not have NaN or inf
    assert not np.isnan(cm).any()
    assert not np.isinf(cm).any()


def test_get_confusion_matrix_unnormalized_vs_normalized():
    """Normalized should be different from unnormalized."""
    y_test = np.array([1, 1, 2, 2])
    predictions = np.array([1, 2, 2, 1])

    cm_norm = get_confusion_matrix(y_test, predictions, normalize=True)
    cm_unnorm = get_confusion_matrix(y_test, predictions, normalize=False)

    assert not np.allclose(cm_norm, cm_unnorm)
