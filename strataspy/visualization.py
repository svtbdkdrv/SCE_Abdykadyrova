import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.ndimage import label as _connected_components


def plot_seismic_slices(seismic, labels=None, x_index=None, y_index=None, z_index=None):
    """Plot representative inline, crossline, and time/depth slices.

    Note: ``labels`` here only affects the figure's suptitle (it does not
    draw the facies labels on the slices). For a version that actually
    overlays the facies labels on top of the seismic (with class-boundary
    contours and class numbers), use plot_seismic_slices_with_facies.
    """

    x_index = seismic.shape[0] // 2 if x_index is None else x_index
    y_index = seismic.shape[1] // 2 if y_index is None else y_index
    z_index = seismic.shape[2] // 2 if z_index is None else z_index

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    slices = [
        (seismic[x_index, :, :], f"Inline slice x={x_index}"),
        (seismic[:, y_index, :], f"Crossline slice y={y_index}"),
        (seismic[:, :, z_index], f"Time/depth slice z={z_index}"),
    ]

    for axis, (slice_data, title) in zip(axes, slices):
        image = axis.imshow(slice_data.T, cmap="seismic", origin="lower", aspect="auto")
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel("Trace index")
        axis.set_ylabel("Sample index")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    if labels is not None:
        fig.suptitle("Seismic slices with facies context", fontweight="bold")

    plt.tight_layout()
    return fig, axes


def _label_slice_with_class_numbers(axis, label_slice, min_pixels=30, fontsize=14):
    """Write each facies class number at the centroid of its largest region.

    Adapted from the exploratory tutorial notebook (see notebooks/). Only
    labels a class if its biggest connected component in this 2D slice has
    at least ``min_pixels`` pixels -- this avoids cluttering the plot with
    numbers on tiny, barely-visible fragments of a class.
    """

    for facies_class in np.unique(label_slice):
        mask = label_slice == facies_class
        components, n_components = _connected_components(mask)
        if n_components == 0:
            continue

        largest_component, largest_size = None, -1
        for component_id in range(1, n_components + 1):
            component_mask = components == component_id
            size = int(component_mask.sum())
            if size > largest_size:
                largest_size, largest_component = size, component_mask

        if largest_size < min_pixels:
            # This class exists in the slice but only as a tiny fragment;
            # skip the label rather than clutter the plot.
            continue

        ys, xs = np.where(largest_component)
        axis.text(
            xs.mean(),
            ys.mean(),
            str(int(facies_class)),
            color="black",
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "black"},
            zorder=10,
        )


def plot_seismic_slices_with_facies(
    seismic,
    labels,
    x_index=None,
    y_index=None,
    z_index=None,
    facies_cmap="Pastel2",
    overlay_alpha=0.35,
    min_component_pixels=30,
):
    """Plot seismic slices next to the same slices with a facies overlay.

    Top row: plain seismic slices (same as plot_seismic_slices).
    Bottom row: the same slices with the facies labels drawn on top --
    a translucent color per class, a green contour at class boundaries,
    and the class number written at the center of its largest region.

    This is the richer, presentation-friendly version of
    plot_seismic_slices: use this one when you want to show *where* each
    facies class actually sits within the seismic volume, not just the
    raw amplitude data.
    """

    x_index = seismic.shape[0] // 2 if x_index is None else x_index
    y_index = seismic.shape[1] // 2 if y_index is None else y_index
    z_index = seismic.shape[2] // 2 if z_index is None else z_index

    slices = [
        (
            seismic[x_index, :, :].T,
            labels[x_index, :, :].T,
            f"Inline slice x={x_index}",
        ),
        (
            seismic[:, y_index, :].T,
            labels[:, y_index, :].T,
            f"Crossline slice y={y_index}",
        ),
        (
            seismic[:, :, z_index].T,
            labels[:, :, z_index].T,
            f"Time/depth slice z={z_index}",
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for col, (slice_data, label_slice, title) in enumerate(slices):
        top_axis = axes[0, col]
        image = top_axis.imshow(
            slice_data, cmap="seismic", origin="lower", aspect="auto"
        )
        top_axis.set_title(title, fontweight="bold")
        top_axis.set_xlabel("Trace index")
        top_axis.set_ylabel("Sample index")

        bottom_axis = axes[1, col]
        bottom_axis.imshow(slice_data, cmap="seismic", origin="lower", aspect="auto")
        bottom_axis.imshow(
            label_slice,
            cmap=facies_cmap,
            alpha=overlay_alpha,
            origin="lower",
            aspect="auto",
        )
        bottom_axis.contour(label_slice, colors="lime", linewidths=2)
        _label_slice_with_class_numbers(
            bottom_axis, label_slice, min_pixels=min_component_pixels
        )
        bottom_axis.set_title(f"{title} + facies", fontweight="bold")
        bottom_axis.set_xlabel("Trace index")
        bottom_axis.set_ylabel("Sample index")

    fig.colorbar(
        image, ax=axes, shrink=0.9, pad=0.02, label="Seismic reflection amplitude"
    )
    fig.suptitle(
        "Seismic volume slices and facies overlay", fontweight="bold", fontsize=16
    )

    return fig, axes


def plot_label_distribution(labels):
    """Plot the distribution of facies labels."""

    unique_labels, counts = np.unique(labels[labels != 0], return_counts=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(unique_labels.astype(str), counts, color="steelblue")
    ax.set_title("Facies label distribution", fontweight="bold")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    plt.tight_layout()
    return fig, ax


def plot_confusion_matrices(cm_rf, cm_svm):
    """Plot normalized confusion matrices for Random Forest and SVM."""

    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 24,
            "axes.labelsize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
        }
    )

    fig, ax = plt.subplots(1, 2, figsize=(16, 7))

    hm1 = sns.heatmap(
        cm_rf,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=2,
        linecolor="black",
        cbar=False,
        annot_kws={"size": 16, "weight": "bold"},
        ax=ax[0],
    )
    ax[0].set_title("Random Forest", fontweight="bold")
    ax[0].set_xlabel("Predicted Label", fontweight="bold")
    ax[0].set_ylabel("True Label", fontweight="bold")

    threshold_rf = cm_rf.max() / 2 if cm_rf.size else 0
    for text, value in zip(hm1.texts, cm_rf.flatten()):
        text.set_color("white" if value > threshold_rf else "black")

    hm2 = sns.heatmap(
        cm_svm,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        linewidths=2,
        linecolor="black",
        cbar=False,
        annot_kws={"size": 16, "weight": "bold"},
        ax=ax[1],
    )
    ax[1].set_title("SVM", fontweight="bold")
    ax[1].set_xlabel("Predicted Label", fontweight="bold")
    ax[1].set_ylabel("True Label", fontweight="bold")

    threshold_svm = cm_svm.max() / 2 if cm_svm.size else 0
    for text, value in zip(hm2.texts, cm_svm.flatten()):
        text.set_color("white" if value > threshold_svm else "black")

    plt.tight_layout()
    return fig, ax
