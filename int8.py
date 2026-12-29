from ultralytics import YOLO
from pathlib import Path


model = YOLO("src/models/YOLO/yolo11n.pt")

engine_path = model.export(
    format="engine",
    imgsz=640,
    quantize=8,
    data="src/datasets/calibration/calibration.yaml",
    batch=1,
    dynamic=False,
    device=0,
    nms=False,
)

print(f"TensorRT Engine 생성 완료: {engine_path}")

# 파일 이름 변경
int8_engine_path = Path(engine_path).replace("src/models/YOLO/yolo11n_int8.engine")

print(f"INT8 Engine: {int8_engine_path}")