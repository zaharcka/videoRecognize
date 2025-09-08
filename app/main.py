# main.py
import os, shutil, tempfile, math
import uvicorn
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from typing import List, Optional
from analyzer import VideoAnalyzer

app = FastAPI(title="Video Analyzer (CPU)", version="1.0")

MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 40.0

ANALYZER = VideoAnalyzer(model_type="yolov8n", device="cpu", half_precision=False, imgsz=416, conf=0.4)

@app.get("/health")
def health():
    return {"status": "ok"}

def get_video_duration_seconds(path: str) -> float:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Не удалось открыть видео")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps > 0 else 0.0
    finally:
        cap.release()
    return float(duration)

@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    words: Optional[str] = Form(""),
    batch_size: Optional[int] = Form(16),
    detection_threshold: Optional[int] = Form(4),
    imgsz: Optional[int] = Form(416),
    frame_skip: Optional[int] = Form(1),
    conf: Optional[float] = Form(0.4)
):
    suffix = os.path.splitext(file.filename)[1] or ".mp4"
    tmp_dir = tempfile.mkdtemp(prefix="upload_")
    tmp_path = os.path.join(tmp_dir, "upload" + suffix)

    try:
        with open(tmp_path, "wb") as f:
            contents = await file.read()
            if len(contents) > MAX_BYTES:
                raise HTTPException(status_code=400, detail="File too large (>25 MB)")
            f.write(contents)

        duration = get_video_duration_seconds(tmp_path)
        if duration > MAX_SECONDS:
            raise HTTPException(status_code=400, detail=f"Video too long (>10s). duration={duration:.2f}s")

        import json
        words_list = []
        if words:
            try:
                parsed = json.loads(words)
                if isinstance(parsed, list):
                    words_list = [str(x) for x in parsed]
                else:
                    words_list = [str(parsed)]
            except Exception:
                words_list = [w.strip() for w in words.split(",") if w.strip()]

        analyzer = VideoAnalyzer(model_type="yolov8n", device="cpu", half_precision=False, imgsz=imgsz, conf=conf)
        found_any, found_list = analyzer.analyze_video(
            tmp_path,
            words_to_detect=words_list,
            detection_threshold=int(detection_threshold),
            batch_size=int(batch_size),
            frame_skip=int(frame_skip)
        )

        return JSONResponse(content={"somethingFound": found_any, "found": found_list})

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
