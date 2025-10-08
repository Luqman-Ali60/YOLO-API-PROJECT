# app/main.py
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from pathlib import Path

from app.config import MODEL_PATH, UPLOAD_DIR, RESULTS_DIR, CONF_THRESHOLD
from app.utils import save_upload_file, parse_yolo_results, save_annotated_image_from_results

app = FastAPI(title="YOLO Detection API with Image Output")

# CORS - allow all for development (adjust in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load model (fail-fast so you get clear error if path wrong)
try:
    model = YOLO(str(MODEL_PATH))
except Exception as e:
    # If model not found or fails to load, raise a clear runtime error
    raise RuntimeError(f"Failed to load YOLO model from {MODEL_PATH}: {e}")

# Serve annotated images at /results
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")

@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    # 1) Save the upload
    try:
        img_path, file_id = save_upload_file(file, UPLOAD_DIR)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving file: {e}")

    # 2) Run YOLO inference (let ultralytics optionally save)
    try:
        results = model.predict(
            source=str(img_path),
            conf=CONF_THRESHOLD,
            save=True,                    # ultralytics will write outputs into RESULTS_DIR/<file_id>/
            project=str(RESULTS_DIR),
            name=file_id,
            exist_ok=True
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error running YOLO inference: {e}")

    # 3) Parse detections
    detections = parse_yolo_results(results, model)

    # 4) Ensure annotated image exists (create from results if needed)
    annotated_image_path = RESULTS_DIR / file_id / img_path.name
    try:
        saved_path = save_annotated_image_from_results(results, annotated_image_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Annotated image not found: {e}")

    # 5) Return absolute URL for frontend convenience
    base_url = str(request.base_url).rstrip("/")
    annotated_image_url = f"{base_url}/results/{file_id}/{saved_path.name}"

    return {"detections": detections, "annotated_image": annotated_image_url}

@app.get("/status")
async def status():
    return {"message": "YOLO API is running"}

# IMPORTANT: mount the static frontend LAST so it does not intercept API POSTs
static_dir = Path(__file__).resolve().parent.parent / "static"
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
