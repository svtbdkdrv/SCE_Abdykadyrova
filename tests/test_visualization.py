import matplotlib

matplotlib.use("Agg")

import numpy as np

from strataspy.visualization import (
    plot_confusion_matrices,
    plot_label_distribution,
    plot_seismic_slices,
    plot_seismic_slices_with_facies,
)


def test_plot_seismic_slices_returns_fig_axes():
    seismic = np.random.rand(8, 8, 8)
    labels = np.zeros((8, 8, 8), dtype=int)

    fig, axes = plot_seismic_slices(seismic, labels=labels)

    assert len(axes) == 3
    assert fig is not None


def test_plot_label_distribution_handles_nonzero_labels():
    labels = np.zeros((4, 4, 4), dtype=int)
    labels[1, 1, 1] = 1
    labels[2, 2, 2] = 2

    fig, ax = plot_label_distribution(labels)

    assert fig is not None
    assert len(ax.patches) == 2


def test_plot_confusion_matrices_returns_fig_axes():
    cm = np.array([[0.7, 0.3], [0.2, 0.8]])

    fig, axes = plot_confusion_matrices(cm, cm)

    assert fig is not None
    assert len(axes) == 2


def test_plot_seismic_slices_with_facies_returns_fig_axes():
    seismic = np.random.rand(12, 12, 12)
    labels = np.zeros((12, 12, 12), dtype=int)
    labels[:6, :, :] = 1
    labels[6:, :, :] = 2

    fig, axes = plot_seismic_slices_with_facies(seismic, labels)

    assert fig is not None
    # 2 rows (plain / with facies) x 3 columns (inline, crossline, time)
    assert axes.shape == (2, 3)


def test_plot_seismic_slices_with_facies_handles_single_class():
    """Should not crash when a slice only contains one facies class."""

    seismic = np.random.rand(10, 10, 10)
    labels = np.ones((10, 10, 10), dtype=int)

    fig, axes = plot_seismic_slices_with_facies(seismic, labels, min_component_pixels=1)

    assert fig is not None