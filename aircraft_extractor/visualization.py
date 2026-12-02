
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def visualize_detections(
    image,
    detections,
    title="Aircraft detections",
    figsize=(12, 12),
):
    """
    Visualize aircraft detections on an image.

    Args:
        image: PIL Image or RGB NumPy array.
        detections: List of detection dictionaries.
        title: Plot title.
        figsize: Figure dimensions.
    """

    _, ax = plt.subplots(figsize=figsize)

    ax.imshow(image)

    for i, detection in enumerate(detections):

        x_min, y_min, x_max, y_max = detection["bbox"]

        confidence = detection["confidence"]
        label = detection["label"]

        width = x_max - x_min
        height = y_max - y_min

        # Draw bounding box.
        rect = patches.Rectangle(
            (x_min, y_min),
            width,
            height,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )

        ax.add_patch(rect)

        # Display detection information.
        ax.text(
            x_min,
            max(0, y_min - 5),
            f"{i + 1}: {label} ({confidence:.2f})",
            color="white",
            fontsize=9,
            bbox=dict(
                facecolor="green",
                alpha=0.8,
                pad=2,
            ),
        )

    ax.set_title(
        f"{title} | Total detections: {len(detections)}"
    )

    ax.axis("off")

    plt.tight_layout()
    plt.show()


def compare_nms(
    image,
    detections_before,
    detections_after,
    iou_threshold,
    figsize=(18, 9),
):
    """
    Display detections before and after NMS side by side.
    """

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    comparisons = [
        (axes[0], detections_before, "Before NMS"),
        (axes[1], detections_after, f"After NMS (IoU={iou_threshold})"),
    ]

    for ax, detections, title in comparisons:

        ax.imshow(image)

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]

            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="lime",
                facecolor="none",
            )

            ax.add_patch(rect)

            ax.text(
                x1,
                max(0, y1 - 5),
                f'{detection["confidence"]:.2f}',
                color="white",
                fontsize=9,
                bbox=dict(facecolor="green", alpha=0.8),
            )

        ax.set_title(
            f"{title}\nDetections: {len(detections)}"
        )

        ax.axis("off")

    plt.tight_layout()
    plt.show()