from ultralytics import YOLO
import cv2
import os
from normalize import normalize_species

# ---------------- LOAD MODEL ----------------
model = YOLO("runs/detect/train/weights/best.pt")

def predict_image(
    image_path,
    output_path="output.jpg",
    conf=0.25,
    imgsz=640
):
    """
    Run fish detection on a single image.

    Args:
        image_path (str): input image path
        output_path (str): output image path
        conf (float): confidence threshold
        imgsz (int): inference image size

    Returns:
        list: detected species (unique)
    """

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ Image not found: {image_path}")

    # Run YOLO
    results = model(image_path, conf=conf, imgsz=imgsz)

    img = cv2.imread(image_path)
    detected_species = set()

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            raw_label = model.names[cls_id]
            species = normalize_species(raw_label)
            detected_species.add(species)

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = f"{species} {confidence:.2f}"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imwrite(output_path, img)

    print(f"✅ Saved detected image → {output_path}")

    if detected_species:
        print("🐟 Detected species:", ", ".join(sorted(detected_species)))
    else:
        print("⚠️ No fish detected")

    return sorted(detected_species)


# ---------------- CLI TEST ----------------
if __name__ == "__main__":
    predict_image(
        image_path="test.jpg",
        output_path="output.jpg",
        conf=0.25,
        imgsz=640
    )
