import csv
from pathlib import Path

import cv2
import numpy as np

from aircraft_segmenter.orientation import heading_degrees


def _pick_nose_by_taper(
    pts: np.ndarray,
    projections: np.ndarray,
    idx_a: int,
    idx_b: int,
    end_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Обирає ніс серед двох крайніх точок за меншою кількістю пікселів біля краю."""
    p_min = float(projections.min())
    p_max = float(projections.max())
    span = p_max - p_min
    if span <= 0:
        return pts[idx_a], pts[idx_b]

    zone = span * end_fraction
    count_near_min = int(np.sum(projections <= p_min + zone))
    count_near_max = int(np.sum(projections >= p_max - zone))

    if projections[idx_a] < projections[idx_b]:
        min_pt, max_pt = pts[idx_a], pts[idx_b]
    else:
        min_pt, max_pt = pts[idx_b], pts[idx_a]

    if count_near_min < count_near_max:
        return min_pt, max_pt
    if count_near_max < count_near_min:
        return max_pt, min_pt

    center = pts.mean(axis=0)
    dist_min = np.linalg.norm(min_pt - center)
    dist_max = np.linalg.norm(max_pt - center)
    return (min_pt, max_pt) if dist_min >= dist_max else (max_pt, min_pt)


def extract_nose_tail_pca(
    mask: np.ndarray,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Знаходить координати (x, y) носа та хвоста по масці через PCA."""
    mask_arr = np.asarray(mask)
    ys, xs = np.where(mask_arr > 0)
    if len(xs) < 2:
        raise ValueError("На масці недостатньо пікселів для побудови головної осі.")

    pts = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    centered = pts - pts.mean(axis=0)

    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)

    principal_axis = eigvecs[:, int(np.argmax(eigvals))]
    principal_axis = principal_axis / np.linalg.norm(principal_axis)

    projections = centered @ principal_axis
    min_idx = int(np.argmin(projections))
    max_idx = int(np.argmax(projections))

    nose, tail = _pick_nose_by_taper(
        pts=pts,
        projections=projections,
        idx_a=min_idx,
        idx_b=max_idx,
    )
    return (float(nose[0]), float(nose[1])), (float(tail[0]), float(tail[1]))


def _prepare_base_image(item: dict, mask_uint8: np.ndarray) -> np.ndarray:
    """Готує базове зображення для візуалізації: бере item['image'] або маску."""
    img = item.get("image")
    if img is None:
        return cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2BGR)

    img_arr = np.asarray(img)
    if img_arr.dtype != np.uint8:
        if img_arr.max() <= 1.0:
            img_arr = (img_arr * 255).clip(0, 255).astype(np.uint8)
        else:
            img_arr = img_arr.clip(0, 255).astype(np.uint8)

    if img_arr.ndim == 2:
        return cv2.cvtColor(img_arr, cv2.COLOR_GRAY2BGR)
    if img_arr.ndim == 3 and img_arr.shape[2] == 3:
        # Якщо зображення прийшло у форматі RGB (наприклад, з matplotlib/PIL), переводимо в BGR для cv2
        return img_arr.copy()
    return cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2BGR)


def draw_heading_visualization(
    base_image: np.ndarray,
    nose: tuple[float, float],
    tail: tuple[float, float],
    angle: float,
) -> np.ndarray:
    """Малює вісь об'єкта, точки носа/хвоста та кут на зображенні."""
    vis = base_image.copy()
    nose_pt = (int(round(nose[0])), int(round(nose[1])))
    tail_pt = (int(round(tail[0])), int(round(tail[1])))

    cv2.line(vis, tail_pt, nose_pt, (0, 0, 0), 2)

    return vis


def run_pca_on_results(
    segmented_results: list[dict],
    output_dir: str | Path = "outputs/pca_results",
    rgb_input: bool = False,
) -> Path:
    """Обробляє segmented_results[i]['mask'], зберігає візуалізації та CSV."""
    out_dir = Path(output_dir)
    vis_dir = out_dir / "visualizations"
    masks_dir = out_dir / "masks"
    vis_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "orientations_pca.csv"
    rows: list[dict[str, object]] = []

    for i, item in enumerate(segmented_results):
        sample_id = str(item.get("crop_id", f"sample_{i:03d}"))
        mask = np.asarray(item["mask"])
        mask_uint8 = (mask > 0).astype(np.uint8) * 255

        mask_file = masks_dir / f"{sample_id}_mask.png"
        cv2.imwrite(str(mask_file), mask_uint8)

        nose, tail = extract_nose_tail_pca(mask_uint8)
        angle = heading_degrees(nose, tail)

        base_img = _prepare_base_image(item, mask_uint8)
        if rgb_input and base_img.ndim == 3 and base_img.shape[2] == 3:
            base_img = cv2.cvtColor(base_img, cv2.COLOR_RGB2BGR)

        vis = draw_heading_visualization(base_img, nose, tail, angle)
        vis_file = vis_dir / f"{sample_id}_heading.png"
        cv2.imwrite(str(vis_file), vis)

        rows.append(
            {
                "index": i,
                "sample_id": sample_id,
                "mask_score": item.get("mask_score", ""),
                "mask_file": str(mask_file),
                "vis_file": str(vis_file),
                "nose_x": round(nose[0], 2),
                "nose_y": round(nose[1], 2),
                "tail_x": round(tail[0], 2),
                "tail_y": round(tail[1], 2),
                "heading_deg": round(angle, 2),
            }
        )

    fieldnames = [
        "index",
        "sample_id",
        "mask_score",
        "mask_file",
        "vis_file",
        "nose_x",
        "nose_y",
        "tail_x",
        "tail_y",
        "heading_deg",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path