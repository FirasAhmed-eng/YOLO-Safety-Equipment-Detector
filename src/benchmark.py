import time
import torch
from ultralytics import YOLO
from dataset import RoboflowDataset
import numpy as np


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(
    model_path: str,
    test_images,
    warmup: int = 20,
):
    model = YOLO(model_path)

    # -------------------------
    # Warmup
    # -------------------------

    warmup_images = test_images[:warmup]

    for image_path in warmup_images:
        model(
            str(image_path),
            imgsz=640,
            verbose=False,
        )

    synchronize()

    # -------------------------
    # Benchmark
    # -------------------------

    latencies = []

    for image_path in test_images:

        synchronize()

        start = time.perf_counter()

        model(
            str(image_path),
            imgsz=640,
            verbose=False,
        )

        synchronize()

        end = time.perf_counter()

        latency = (end - start) * 1000

        latencies.append(latency)

    # -------------------------
    # Results
    # -------------------------
    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    average_latency = sum(latencies) / len(latencies)

    fps = 1000 / average_latency

    print("\nBenchmark Results")
    print("-----------------")
    print(f"Images:          {len(test_images)}")
    print(f"Average latency: {average_latency:.2f} ms")
    print(f"FPS:             {fps:.2f}")
    print(f"P50 latency:     {p50:.2f} ms")
    print(f"P95 latency:     {p95:.2f} ms")


if __name__ == "__main__":

    test_dataset = RoboflowDataset(
        "dataset/test",
        transforms=None,

    )

    print(f"Test images: {len(test_dataset)}")

    image_paths = [
        sample["image"]
        for sample in test_dataset.samples
    ]

    # benchmark(
    #     model_path="runs/detect/train-6/weights/best.pt",
    #     test_images=image_paths,
    # )
    benchmark(
        model_path="runs/detect/train-6/weights/best.engine",
        test_images=image_paths,
    )
