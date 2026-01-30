from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ultralytics import YOLO
import cv2
import uuid
import os
import psutil

from normalize import normalize_species

# ------------------ APP INIT ------------------
app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

templates = Jinja2Templates(directory="templates")

# ------------------ MODEL ------------------
model = YOLO("runs/detect/train/weights/best.pt")

# ------------------ DIRS ------------------
UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------ SPECIES ------------------
ALL_SPECIES = [
    "angel", "damsel", "grouper", "jack", "parrot",
    "shark", "snapper", "spade", "surgeon",
    "trigger", "tuna", "wrasse", "moorish idol"
]

# ------------------ HOME ------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "original": None,
            "detected": None,
            "species": [],
            "all_species": ALL_SPECIES,
            "stats": None
        }
    )

# =========================================================
# 🖼️ IMAGE DETECTION
# =========================================================
@app.post("/predict", response_class=HTMLResponse)
async def predict_image(request: Request, file: UploadFile = File(...)):
    uid = str(uuid.uuid4())

    input_path = f"{UPLOAD_DIR}/{uid}.jpg"
    output_path = f"{OUTPUT_DIR}/{uid}.jpg"

    with open(input_path, "wb") as f:
        f.write(await file.read())

    cpu_usage = psutil.cpu_percent(interval=0.2)
    memory_usage = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

    results = model(input_path, conf=0.25)
    img = cv2.imread(input_path)

    detected_species = set()

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            species = normalize_species(model.names[cls_id])
            detected_species.add(species)

            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"{species} {conf:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imwrite(output_path, img)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "original": f"/uploads/{uid}.jpg",
            "detected": f"/outputs/{uid}.jpg",
            "species": sorted(detected_species),
            "all_species": ALL_SPECIES,
            "stats": {
                "cpu": round(cpu_usage, 1),
                "memory": round(memory_usage, 1)
            }
        }
    )

# =========================================================
# 🎥 VIDEO DETECTION (FIXED & BROWSER SAFE)
# =========================================================
@app.post("/predict-video", response_class=HTMLResponse)
async def predict_video(request: Request, file: UploadFile = File(...)):
    uid = str(uuid.uuid4())

    input_video = f"{UPLOAD_DIR}/{uid}.mp4"
    output_video = f"{OUTPUT_DIR}/{uid}_out.mp4"  # ✅ MP4 for browser

    with open(input_video, "wb") as f:
        f.write(await file.read())

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError("Cannot open uploaded video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps == 0:
        fps = 25

    # ✅ Browser-safe MP4 codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    detected_species = set()
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1

        # 🔥 Skip frames for speed
        if frame_id % 3 != 0:
            out.write(frame)
            continue

        results = model(frame, imgsz=320, conf=0.25)

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                species = normalize_species(model.names[cls_id])
                detected_species.add(species)

                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{species} {conf:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        out.write(frame)

    cap.release()
    out.release()

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "original": f"/uploads/{uid}.mp4",
            "detected": f"/outputs/{uid}_out.mp4",
            "species": sorted(detected_species),
            "all_species": ALL_SPECIES,
            "stats": None
        }
    )
