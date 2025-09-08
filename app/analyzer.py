# analyzer.py
import cv2
import torch
from ultralytics import YOLO
from typing import List, Dict, Tuple

class VideoAnalyzer:
    def __init__(self,
                 model_type: str = "yolov8n",
                 device: str = "cpu",
                 half_precision: bool = False,
                 imgsz: int = 416,
                 conf: float = 0.4):
        self.model_type = model_type
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

        self.model = YOLO(f"{model_type}.pt")
        self.model.to(self.device)

        # half precision на CPU не имеет смысла
        if self.device.startswith("cuda") and half_precision:
            try:
                self.model.half()
            except Exception:
                pass

    def analyze_video(self,
                      video_path: str,
                      words_to_detect: List[str],
                      detection_threshold: int = 4,
                      batch_size: int = 16,
                      frame_skip: int = 1) -> Tuple[bool, List[Dict[str,int]]]:
        target_set = set([w.strip() for w in words_to_detect if isinstance(w, str) and w.strip()])

        counts = {}
        total_detections = 0
        frames_batch = []
        frame_index = 0

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Не удалось открыть видео")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1
            if frame_index % frame_skip != 0:
                continue

            try:
                frame_resized = cv2.resize(frame, (self.imgsz, self.imgsz))
            except Exception:
                frame_resized = frame

            frames_batch.append(frame_resized)

            if len(frames_batch) >= batch_size:
                batch_counts = self._process_batch(frames_batch, target_set)
                for k,v in batch_counts.items():
                    counts[k] = counts.get(k, 0) + v
                    total_detections += v
                frames_batch = []
                if total_detections >= detection_threshold:
                    break

        if frames_batch and total_detections < detection_threshold:
            batch_counts = self._process_batch(frames_batch, target_set)
            for k,v in batch_counts.items():
                counts[k] = counts.get(k, 0) + v
                total_detections += v

        cap.release()
        found_any = total_detections >= detection_threshold
        found_list = [{"class": k, "count": v} for k, v in counts.items() if v > 0]
        found_list.sort(key=lambda x: x["count"], reverse=True)
        return found_any, found_list

    def _process_batch(self, frames_batch, target_set):
        counts = {}
        results = self.model(frames_batch, verbose=False, conf=self.conf, device=self.device, imgsz=self.imgsz)
        for result in results:
            for box in result.boxes:
                try:
                    class_id = int(box.cls[0])
                except Exception:
                    continue
                class_name = self.model.names.get(class_id, str(class_id))
                if not target_set or class_name in target_set:
                    counts[class_name] = counts.get(class_name, 0) + 1
        return counts
