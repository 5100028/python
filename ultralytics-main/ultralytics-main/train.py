from ultralytics import YOLO
model = YOLO("./weights/yolov8n.pt")  # load a pretrained model (recommended for training)
if __name__=='__main__':
    train_results = model.train(
        data ="./ultralytics/cfg/datasets/train2025.yaml",
        epochs=500,
        batch=6,
        imgsz=120,
        device=0,
        optimizer='SGD',
        hsv_h=0.25,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1,
        erasing=0.4,
        auto_augment=None,
 
    )