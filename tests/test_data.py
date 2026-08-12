import zipfile

import numpy as np
import pytest

from strataspy.data import download_f3_data, load_seismic


def test_load_seismic_returns_two_arrays(tmp_path):
    """Load a saved subset from disk."""

    size = "medium"
    data_dir = tmp_path / size
    data_dir.mkdir()

    fake_seismic = np.random.rand(10, 10, 10)
    fake_labels = np.zeros((10, 10, 10))

    np.save(data_dir / "seismic.npy", fake_seismic)
    np.save(data_dir / "labels.npy", fake_labels)

    seismic, labels = load_seismic(size=size, data_path=str(tmp_path) + "/")

    assert seismic.shape == (10, 10, 10)
    assert labels.shape == (10, 10, 10)


def test_load_seismic_wrong_path():
    """Missing files should raise a file error."""

    with pytest.raises(FileNotFoundError):
        load_seismic(size="medium", data_path="nonexistent_path/")


def test_download_f3_data_extracts_local_archive(tmp_path):
    """Download helper should work with a local file URI."""

    archive_source = tmp_path / "source.zip"
    archive_contents = tmp_path / "archive_contents"
    dataset_dir = archive_contents / "small"
    dataset_dir.mkdir(parents=True)

    seismic = np.ones((3, 3, 3), dtype=float)
    labels = np.zeros((3, 3, 3), dtype=int)
    labels[1, 1, 1] = 1

    np.save(dataset_dir / "seismic.npy", seismic)
    np.save(dataset_dir / "labels.npy", labels)

    with zipfile.ZipFile(archive_source, "w") as zip_file:
        zip_file.write(dataset_dir / "seismic.npy", arcname="small/seismic.npy")
        zip_file.write(dataset_dir / "labels.npy", arcname="small/labels.npy")

    output_dir = tmp_path / "downloaded"
    download_f3_data(
        archive_source.as_uri(),
        output_dir=str(output_dir),
        archive_name="f3_dataset.zip",
    )

    loaded_seismic, loaded_labels = load_seismic(
        size="small", data_path=str(output_dir) + "/"
    )

    assert loaded_seismic.shape == (3, 3, 3)
    assert loaded_labels[1, 1, 1] == 1


def test_load_seismic_all_sizes(tmp_path):
    """Test loading all dataset sizes."""
    for size in ["small", "medium", "full", "train"]:
        data_dir = tmp_path / size
        data_dir.mkdir(exist_ok=True)

        fake_seismic = np.random.rand(5, 5, 5)
        fake_labels = np.random.randint(1, 5, (5, 5, 5))

        np.save(data_dir / "seismic.npy", fake_seismic)
        np.save(data_dir / "labels.npy", fake_labels)

        seismic, labels = load_seismic(size=size, data_path=str(tmp_path) + "/")
        assert seismic.shape == (5, 5, 5)
        assert labels.shape == (5, 5, 5)


def test_load_seismic_invalid_size_raises_error(tmp_path):
    """Invalid size parameter should raise ValueError."""
    with pytest.raises(ValueError):
        load_seismic(size="invalid", data_path=str(tmp_path) + "/")


def test_download_f3_data_creates_output_directory(tmp_path):
    """Download should create output directory if it doesn't exist."""
    archive_source = tmp_path / "source.zip"
    dataset_dir = tmp_path / "archive_contents" / "small"
    dataset_dir.mkdir(parents=True)

    np.save(dataset_dir / "seismic.npy", np.ones((2, 2, 2)))
    np.save(dataset_dir / "labels.npy", np.zeros((2, 2, 2)))

    with zipfile.ZipFile(archive_source, "w") as z:
        z.write(dataset_dir / "seismic.npy", arcname="small/seismic.npy")
        z.write(dataset_dir / "labels.npy", arcname="small/labels.npy")

    output_dir = tmp_path / "new_output" / "nested"
    download_f3_data(
        archive_source.as_uri(),
        output_dir=str(output_dir),
        archive_name="f3_dataset.zip",
    )

    assert (output_dir / "small").exists()
