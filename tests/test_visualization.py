import matplotlib

matplotlib.use("Agg")

import numpy as np

from strataspy.visualization import plot_confusion_matrices, plot_label_distribution, plot_seismic_slices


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
