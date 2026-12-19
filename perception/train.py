from ultralytics import YOLO

model = YOLO("yolo26n-seg.pt")

model.train(
    data="mushroom.yaml",
    epochs=30,
    imgsz=640,
    batch=4,
    device="mps",
    workers=0,
    name="baseline_30"
)