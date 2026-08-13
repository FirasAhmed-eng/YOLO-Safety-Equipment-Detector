from ultralytics import YOLO
from pathlib import Path


def load_model(model_name):
    model = YOLO(model_name)
    return model


def export_tensorrt(model_path: str,quantize):
    model = YOLO(model_path)

    engine_path = model.export(
        format="engine",
        device=0,
        quantize=quantize
    )

    return YOLO(engine_path)
