from model import export_tensorrt, load_model


def fp32_train(model_path, data="data.yaml", epochs=20, imgsz=640, batch=16, device=0):
    model = load_model(model_path)
    model.train(data=data, epochs=epochs, imgsz=imgsz,
                batch=batch, device=device)

    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")


def fp16_train(model_path, image_path, imgsz=640, verbose=False):
    trt_model = export_tensorrt(model_path=model_path, quantize=16)
    results = trt_model(str(image_path), imgsz=imgsz, verbose=verbose)

    return results


def int8_train(model_path, image_path, imgsz=640, verbose=False):
    trt_model = export_tensorrt(model_path=model_path, quantize=8)
    results = trt_model(str(image_path), imgsz=imgsz, verbose=verbose)

    return results
