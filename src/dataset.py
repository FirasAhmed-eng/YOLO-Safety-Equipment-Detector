from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class RoboflowDataset(Dataset):

    """
    PyTorch Dataset for Roboflow YOLO datasets.

    Label format (YOLO):
        class x_center y_center width height
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

    def __init__(self, root: str | Path, transforms=None):
        self.root = Path(root)
        self.transforms = transforms

        self.image_dir = self.root / "images"
        self.label_dir = self.root / "labels"

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}")

        if not self.label_dir.exists():
            raise FileNotFoundError(
                f"Label directory not found: {self.label_dir}")

        self.samples = self._load_samples()

    def _load_samples(self) -> list[dict]:
        samples = []

        for image_path in sorted(self.image_dir.iterdir()):

            if image_path.suffix.lower() not in self.IMAGE_EXTENSIONS:
                continue  # skip

            # It will take the image name and add .txt
            label_path = self.label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Missing label for image: {image_path.name}"
                )

            samples.append(
                {
                    "image": image_path,
                    "label": label_path,
                }
            )

        if not samples:
            raise RuntimeError(f"No images found in {self.image_dir}")

        return samples

    def __len__(self):
        return len(self.samples)

    def _load_labels(self, label_path: Path):
        """
        Reads a YOLO label file.

        Returns
        -------
        boxes : Tensor [N,4]
            (x_center, y_center, width, height)

        labels : Tensor [N]
            class ids
        """

        boxes = []
        labels = []

        with open(label_path, "r") as f:

            for line in f:

                values = line.strip().split()

                if len(values) != 5:
                    continue

                cls, x, y, w, h = map(float, values)

                labels.append(int(cls))
                boxes.append([x, y, w, h])

        return boxes, labels

    def __getitem__(self, index):

        sample = self.samples[index]

        image_path = sample["image"]
        label_path = sample["label"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        boxes, labels = self._load_labels(label_path)

        if self.transforms is not None:
            transformed = self.transforms(
                image=np.array(image),
                bboxes=boxes,
                class_labels=labels,
            )

            image = transformed["image"]

            boxes = torch.tensor(
                transformed["bboxes"],
                dtype=torch.float32,
            )

            labels = torch.tensor(
                transformed["class_labels"],
                dtype=torch.long,
            )

        return {
            "image": image,
            "boxes": boxes,
            "labels": labels,
            "path": image_path,
        }
