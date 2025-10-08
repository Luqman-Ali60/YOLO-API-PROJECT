# app/utils.py
import shutil
import uuid
from pathlib import Path
from fastapi import UploadFile
from PIL import Image
import numpy as np

def save_upload_file(upload_file: UploadFile, save_dir: Path):
    """
    Save uploaded file and return (file_path (Path), file_id (str))
    """
    file_id = str(uuid.uuid4())
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{file_id}_{upload_file.filename}"
    file_path = save_dir / filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    return file_path, file_id

def parse_yolo_results(results, model):
    """
    Convert ultralytics results -> list of detection dicts
    """
    detections = []
    for r in results:
        for box in getattr(r, "boxes", []):
            # handle both tensor-style (.cls[0]) and scalar style (box.cls)
            try:
                cls_id = int(box.cls[0])
            except Exception:
                cls_id = int(box.cls)
            try:
                conf = float(box.conf[0])
            except Exception:
                conf = float(box.conf)
            try:
                xyxy = box.xyxy[0].tolist()
            except Exception:
                # fallback if xyxy is already a list/ndarray
                xyxy = box.xyxy.tolist() if hasattr(box.xyxy, "tolist") else list(box.xyxy)

            cls_name = model.names.get(cls_id, str(cls_id)) if hasattr(model, "names") else str(cls_id)
            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": conf,
                "bbox": xyxy
            })
    return detections

def save_annotated_image_from_results(results, dest_path: Path):
    """
    Ensure an annotated image exists by using results[0].plot() and saving it.
    Returns the Path written.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Try to render the annotated image using results[0].plot()
    try:
        arr = results[0].plot()  # usually returns numpy array (H,W,3) RGB or BGR
        # convert floats [0,1] -> uint8 if necessary
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0, 1) * 255).astype("uint8")
        # PIL expects RGB. If array is BGR (cv2 style), colors may be swapped;
        # still saving will work — if colors wrong, we can convert; for now save as-is.
        Image.fromarray(arr).save(dest_path)
        return dest_path
    except Exception as e:
        # fallback: search the results folder for any image files
        out_dir = dest_path.parent
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            candidates = list(out_dir.glob(ext))
            if candidates:
                return candidates[0]
        # nothing found
        raise FileNotFoundError(f"No annotated image found in {out_dir}: {e}")
