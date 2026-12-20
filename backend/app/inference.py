"""Face detection and emotion inference.

Preprocessing follows the notebook (emotion_detector_kaggle.ipynb) and the old browser app:
  1. YuNet finds faces on a copy at most 640 px wide; the largest face is used (notebook `face_box`).
  2. A square crop of side max(w, h) * face_scale around the face centre; outside the image is black
     (notebook `crop_square`).
  3. If `lowres` > 0, shrink so the short side is `lowres` px (notebook `LowRes`).
  4. Grayscale or colour, resize to img_size x img_size, normalise with mean/std (notebook `eval_tf`).
Each model's labels.json holds these settings, so models can be swapped without code changes.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

YUNET_SCORE = 0.7
DETECT_MAX_SIDE = 640


@dataclass
class FaceBox:
    x: int
    y: int
    width: int
    height: int
    score: float


class FaceDetector:
    """YuNet via OpenCV. cv2.FaceDetectorYN is stateful (input size), so calls are serialised."""

    def __init__(self, model_path: Path):
        self._det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), YUNET_SCORE)
        self._lock = threading.Lock()

    def detect(self, im: Image.Image) -> list[FaceBox]:
        sc = min(1.0, DETECT_MAX_SIDE / max(im.size))
        small = im.resize((max(1, round(im.width * sc)), max(1, round(im.height * sc)))) if sc < 1 else im
        bgr = cv2.cvtColor(np.asarray(small.convert("RGB")), cv2.COLOR_RGB2BGR)
        with self._lock:
            self._det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = self._det.detect(bgr)
        if faces is None:
            return []
        boxes = [
            FaceBox(*(int(round(float(v) / sc)) for v in f[:4]), score=float(f[-1]))
            for f in faces
        ]
        return sorted(boxes, key=lambda b: b.width * b.height, reverse=True)


@dataclass
class EmotionModel:
    key: str
    name: str
    onnx_path: Path
    labels_path: Path
    description: str = ""
    _session: ort.InferenceSession | None = field(default=None, repr=False)
    _cfg: dict | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def available(self) -> bool:
        return self.onnx_path.is_file() and self.labels_path.is_file()

    @property
    def config(self) -> dict:
        if self._cfg is None:
            self._cfg = json.loads(self.labels_path.read_text())
        return self._cfg

    @property
    def classes(self) -> list[str]:
        return self.config["classes"]

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def session(self) -> ort.InferenceSession:
        # Loaded lazily: the V6 ensemble is ~420 MB and takes a few seconds.
        with self._lock:
            if self._session is None:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._session = ort.InferenceSession(
                    str(self.onnx_path), opts, providers=["CPUExecutionProvider"]
                )
            return self._session

    def preprocess(self, im: Image.Image, box: FaceBox | None) -> np.ndarray:
        cfg = self.config
        size = cfg.get("img_size", 112)
        lowres = cfg.get("lowres", 48)
        face_scale = cfg.get("face_scale", 1.3)
        gray = cfg.get("grayscale", True)
        mean = np.array(cfg.get("mean", [0.5] * 3), dtype=np.float32)
        std = np.array(cfg.get("std", [0.5] * 3), dtype=np.float32)

        if box is not None:
            side = max(1, int(max(box.width, box.height) * face_scale))
            cx, cy = box.x + box.width // 2, box.y + box.height // 2
            left, top = cx - side // 2, cy - side // 2
            im = im.crop((left, top, left + side, top + side))  # PIL fills outside with black
        if gray:
            im = im.convert("L").convert("RGB")  # ITU-R 601 luma, same as torchvision Grayscale
        if lowres and min(im.size) > lowres:
            r = lowres / min(im.size)
            im = im.resize((max(1, round(im.width * r)), max(1, round(im.height * r))), Image.BILINEAR)
        im = im.resize((size, size), Image.BILINEAR)

        x = np.asarray(im, dtype=np.float32) / 255.0
        x = (x - mean) / std
        return x.transpose(2, 0, 1)[None].astype(np.float32)

    def predict(self, im: Image.Image, box: FaceBox | None) -> list[float]:
        sess = self.session()
        x = self.preprocess(im, box)
        out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].astype(np.float64)
        # Logits (EmotiEffLib) or log-probabilities (V6): softmax handles both.
        e = np.exp(out - out.max())
        return (e / e.sum()).tolist()
