import torch
from dataset import RoboflowDataset
from transform import get_train_transforms
from model import load_model, export_tensorrt
from train import fp32_train, fp16_train, int8_train
if __name__ == '__main__':
    train_transform = get_train_transforms()

    train_dataset = RoboflowDataset(
        "dataset/train", transforms=None)
    print(len(train_dataset))

    model = load_model("yolov8n.pt")
    fp32 = fp32_train(model, data="data.yaml", )
    image_path = train_dataset.samples[0]["image"]

    trt_model_path = "runs/detect/train-6/weights/best.pt"
    fp16 = fp16_train(trt_model_path, image_path)

    int8 = int8_train(trt_model_path, image_path)
    