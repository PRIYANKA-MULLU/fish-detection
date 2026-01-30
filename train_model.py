from ultralytics import YOLO

if __name__ == "__main__":
    # Load YOLOv8 nano model
    model = YOLO("yolov8n.pt")

    # Train the model
    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=8
    )
