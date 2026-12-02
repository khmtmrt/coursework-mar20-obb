from aircraft_extractor.detector import AircraftDetector
from PIL import Image
from aircraft_extractor.bbox_utils import (
    calculate_iou,
    validate_bbox,
    apply_nms,
    filter_detections,
)


def test_detector_module() -> None:
    # Initialize detector
    detector = AircraftDetector(
        box_threshold=0.30,
        text_threshold=0.25,
        device="auto"
    )

    # Load an image
    image_path = "MAR20/JPEGImages/125.jpg"

    image = Image.open(image_path).convert("RGB")

    # Run detection
    detections = detector.detect(image)

    # Display results
    print(f"Detected aircrafts: {len(detections)}")

    for i, detection in enumerate(detections):

        print(f"\nAircraft {i + 1}")
        print(f"Bounding box: {detection['bbox']}")
        print(f"Confidence: {detection['confidence']:.3f}")
        print(f"Label: {detection['label']}")


def test_bbox_utils_module() -> None:
    # Test 1: IoU
    bbox1 = [100, 100, 300, 250]
    bbox2 = [150, 120, 350, 270]

    print("IoU:", calculate_iou(bbox1, bbox2))


    # Test 2: Bounding-box validation
    bbox = [100, 100, 300, 250]

    print(
        "Valid:",
        validate_bbox(bbox, image_width=800, image_height=800)
    )


    # Test 3: NMS
    detections = [
        {
            "bbox": [100, 100, 300, 250],
            "confidence": 0.92,
            "label": "airplane",
        },
        {
            "bbox": [110, 105, 305, 255],
            "confidence": 0.81,
            "label": "airplane",
        },
        {
            "bbox": [500, 500, 650, 650],
            "confidence": 0.88,
            "label": "airplane",
        },
    ]

    filtered = apply_nms(detections, iou_threshold=0.70)

    print("Detections before NMS:", len(detections))
    print("Detections after NMS:", len(filtered))


    # Test 4: Complete filtering
    filtered = filter_detections(
        detections,
        image_width=800,
        image_height=800,
        min_box_width=10,
        min_box_height=10,
        nms_threshold=0.70,
    )

    print("Final detections:", len(filtered))


def main():
    test_bbox_utils_module()


if __name__ == "__main__":
    main()