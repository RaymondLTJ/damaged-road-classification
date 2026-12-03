"""YOLO inference for a single image: model loading, prediction, annotation.

The model is loaded lazily and cached so the API starts (and /health works)
even when the weights file or ultralytics is missing — in that case inference
raises MODEL_NOT_AVAILABLE instead of substituting a generic model.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.errors import AppError, ErrorCodes

logger = logging.getLogger("roadwatch.inference")

# Documented class policy (docs/DATA_MODEL.md section 5): only the model's
# crack/pothole labels are stored. Anything else is skipped and logged —
# never silently relabelled.
ALLOWED_CLASS_LABELS = frozenset({"crack", "pothole"})

_model = None
_model_lock = threading.Lock()
_predict_lock = threading.Lock()  # ultralytics predict is not re-entrant-safe


def get_model(settings: Settings | None = None):
    """Return the cached YOLO model, loading it on first use."""
    global _model
    settings = settings or get_settings()
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        if not settings.model_available:
            raise AppError(
                ErrorCodes.MODEL_NOT_AVAILABLE,
                f"The detection model is not available. Place the weights file at "
                f"{settings.model_path.name} (see MODEL_PATH).",
                503,
            )
        try:
            from ultralytics import YOLO  # imported lazily: keeps startup light
        except ImportError as exc:
            raise AppError(
                ErrorCodes.MODEL_NOT_AVAILABLE,
                "Ultralytics is not installed. Run: pip install -r requirements.txt",
                503,
            ) from exc
        try:
            _model = YOLO(str(settings.model_path))
        except Exception as exc:  # noqa: BLE001 - any load failure is "unavailable"
            logger.exception("Failed to load model from %s", settings.model_path)
            raise AppError(
                ErrorCodes.MODEL_NOT_AVAILABLE,
                "The model file exists but could not be loaded. Check the backend logs.",
                503,
            ) from exc
    return _model


def run_inference(
    source: Path | str | object,
    *,
    annotated_dest: Path,
    settings: Settings | None = None,
) -> list[dict]:
    """Detect crack/pothole on one image and write an annotated copy.

    ``source`` is a file path for still images, or a BGR numpy frame for
    video (the video worker passes sampled frames directly).

    Returns a list of predictions::

        {"class_label": "pothole",
         "confidence_score": 0.91,
         "bbox": {"x1": 80.0, "y1": 120.0, "x2": 240.0, "y2": 300.0}}

    Coordinate convention: pixel coordinates in the space of *source* —
    the original image for stills, the processed frame for video (video
    frames larger than VIDEO_MAX_SIDE are resized first, so video boxes
    always match the saved snapshot). Origin top-left, (x1, y1) = top-left
    corner, (x2, y2) = bottom-right corner. Confidence is the model's
    prediction confidence — it is not a severity score.
    """
    settings = settings or get_settings()
    model = get_model(settings)

    from PIL import Image  # Pillow is a hard dependency of the image flow

    # numpy frames pass through untouched; paths are stringified for YOLO.
    predict_source = str(source) if isinstance(source, Path) else source

    with _predict_lock:
        results = model.predict(
            source=predict_source,
            conf=settings.confidence_threshold,
            imgsz=settings.image_size,
            verbose=False,
        )
        result = results[0]

        # result.plot() returns a BGR numpy array; save it as RGB.
        annotated = result.plot()
        annotated_dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(annotated[:, :, ::-1]).save(annotated_dest)

        predictions: list[dict] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return predictions

        names = result.names  # {class_id: label}
        xyxy = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()

        for (x1, y1, x2, y2), confidence, class_id in zip(xyxy, confidences, class_ids):
            label = str(names.get(int(class_id), "")).strip().lower()
            if label not in ALLOWED_CLASS_LABELS:
                logger.warning(
                    "Skipping unsupported class label %r from model (policy: never relabel)",
                    label,
                )
                continue
            predictions.append(
                {
                    "class_label": label,
                    "confidence_score": float(confidence),
                    "bbox": {
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                    },
                }
            )
    return predictions
