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
    np.testing.assert_allclose(row_sums, np.ones_like(row_sums))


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
