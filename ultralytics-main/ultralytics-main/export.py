from ultralytics import YOLO

model = YOLO(r"F:\桌面\yolo\ultralytics-main\ultralytics-main\runs\detect\train14\weights\best.pt")  # load a custom trained model

# Export the model
model.export(format="onnx")