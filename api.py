from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import shutil
import os

app = FastAPI()
model = YOLO("runs/detect/train/weights/best.pt")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    file_path = f"{UPLOAD_DIR}/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model.predict(source=file_path, save=True)
    return {"message": "Detection complete", "file": file.filename}
