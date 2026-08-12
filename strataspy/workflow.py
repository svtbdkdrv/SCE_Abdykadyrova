from __future__ import annotations

from dataclasses import dataclass

from .data import available_sizes, download_f3_data, load_seismic
from .evaluation import evaluate_model, get_confusion_matrix
from .features import extract_features
from .models import split_and_scale, train_random_forest, train_svm
from .visualization import (
    plot_confusion_matrices,
    plot_label_distribution,
    plot_seismic_slices,
)


@dataclass
class WorkflowResult:
    size: str
    feature_shape: tuple[int, int]
    random_forest_accuracy: float
    svm_accuracy: float


def run_end_to_end_workflow(
    size: str = "medium",
    data_path: str = "data_subsets/",
    download_url: str | None = None,
    patch_size: int = 11,
    stride: int = 11,
    max_patches: int | None = None,
    test_size: float = 0.2,
    random_state: int = 100,
    show_plots: bool = True,
):
    """Run the full data-to-model pipeline used in the presentation."""

    if size not in available_sizes(data_path):
        if download_url is None:
            raise FileNotFoundError(
                f"Dataset size '{size}' is not available under '{data_path}'. "
                "Provide download_url or download the dataset first."
            )
        download_f3_data(download_url, output_dir=data_path)

    seismic, labels = load_seismic(size=size, data_path=data_path)
    features, patch_labels, feature_metadata = extract_features(
        seismic,
        labels,
        patch_size=patch_size,
        stride=stride,
        max_patches=max_patches,
    )

    X_train, X_test, y_train, y_test, _ = split_and_scale(
        features,
        patch_labels,
        test_size=test_size,
        random_state=random_state,
    )

    rf_model = train_random_forest(X_train, y_train)
    svm_model = train_svm(X_train, y_train)

    rf_predictions = rf_model.predict(X_test)
    svm_predictions = svm_model.predict(X_test)

    rf_accuracy = evaluate_model(y_test, rf_predictions, model_name="Random Forest")
    svm_accuracy = evaluate_model(y_test, svm_predictions, model_name="SVM")

    cm_rf = get_confusion_matrix(y_test, rf_predictions)
    cm_svm = get_confusion_matrix(y_test, svm_predictions)

    if show_plots:
        plot_seismic_slices(seismic, labels)
        plot_label_distribution(labels)
        plot_confusion_matrices(cm_rf, cm_svm)

    return {
        "result": WorkflowResult(
            size=size,
            feature_shape=features.shape,
            random_forest_accuracy=rf_accuracy,
            svm_accuracy=svm_accuracy,
        ),
        "feature_metadata": feature_metadata,
        "models": {
            "random_forest": rf_model,
            "svm": svm_model,
        },
        "predictions": {
            "random_forest": rf_predictions,
            "svm": svm_predictions,
        },
        "confusion_matrices": {
            "random_forest": cm_rf,
            "svm": cm_svm,
        },
    }
