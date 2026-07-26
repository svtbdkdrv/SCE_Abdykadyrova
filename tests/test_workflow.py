import numpy as np

from strataspy import workflow


class DummyModel:
    def __init__(self, predictions):
        self._predictions = np.asarray(predictions)

    def predict(self, _features):
        return self._predictions


def test_run_end_to_end_workflow_orchestrates_steps(tmp_path, monkeypatch):
    data_dir = tmp_path / "medium"
    data_dir.mkdir()

    seismic = np.random.rand(10, 10, 10)
    labels = np.zeros((10, 10, 10), dtype=int)
    labels[2, 2, 2] = 1
    labels[5, 5, 5] = 2
    labels[7, 7, 7] = 1

    np.save(data_dir / "seismic.npy", seismic)
    np.save(data_dir / "labels.npy", labels)

    monkeypatch.setattr(workflow, "available_sizes", lambda _path: ["medium"])
    monkeypatch.setattr(
        workflow, "load_seismic", lambda size, data_path: (seismic, labels)
    )
    monkeypatch.setattr(
        workflow, "plot_seismic_slices", lambda *args, **kwargs: (None, None)
    )
    monkeypatch.setattr(
        workflow, "plot_label_distribution", lambda *args, **kwargs: (None, None)
    )
    monkeypatch.setattr(
        workflow, "plot_confusion_matrices", lambda *args, **kwargs: (None, None)
    )

    def fake_extract_features(*args, **kwargs):
        features = np.array([[1.0, 2.0], [1.2, 1.8], [0.8, 2.2], [1.1, 2.1]])
        patch_labels = np.array([1, 2, 1, 2])
        metadata = {
            "patch_size": kwargs.get("patch_size"),
            "stride": kwargs.get("stride"),
            "n_patches": features.shape[0],
            "n_features": features.shape[1],
        }
        return features, patch_labels, metadata

    monkeypatch.setattr(workflow, "extract_features", fake_extract_features)
    monkeypatch.setattr(
        workflow,
        "split_and_scale",
        lambda features, labels, test_size, random_state: (
            features[:2],
            features[2:],
            labels[:2],
            labels[2:],
            None,
        ),
    )
    monkeypatch.setattr(
        workflow, "train_random_forest", lambda X_train, y_train: DummyModel([1, 2])
    )
    monkeypatch.setattr(
        workflow, "train_svm", lambda X_train, y_train: DummyModel([1, 2])
    )
    monkeypatch.setattr(
        workflow, "evaluate_model", lambda y_test, predictions, model_name="Model": 1.0
    )
    monkeypatch.setattr(
        workflow, "get_confusion_matrix", lambda y_test, predictions: np.eye(2)
    )

    result = workflow.run_end_to_end_workflow(
        size="medium", data_path=str(tmp_path) + "/", show_plots=False
    )

    assert result["result"].size == "medium"
    assert result["result"].feature_shape == (4, 2)
    assert result["result"].random_forest_accuracy == 1.0
    assert result["result"].svm_accuracy == 1.0
    assert result["feature_metadata"]["n_patches"] == 4
    assert result["feature_metadata"]["n_features"] == 2
