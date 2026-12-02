from aircraft_extractor.detector import AircraftDetector
from PIL import Image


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


def main():
    test_detector_module()


if __name__ == "__main__":
    main()