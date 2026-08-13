import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(
    resize=(640, 640),
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    rotation=10,
    brightness=0.2,
    contrast=0.2,
    saturation=0.2,
    hue=0.1,
):
    return A.Compose(
        [
            A.Resize(*resize),

            A.HorizontalFlip(p=0.5),

            A.Rotate(
                limit=rotation,
                border_mode=0,
                p=0.5,
            ),

            A.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
                p=0.5,
            ),

            A.Normalize(
                mean=mean,
                std=std,
            ),

            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
        ),
    )


def get_val_transforms():
    return A.Compose(
        [
            A.Resize(224, 224),
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
        ),
    )