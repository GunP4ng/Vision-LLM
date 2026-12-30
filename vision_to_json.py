import cv2
import json
import os

from ultralytics import YOLO


YOLO_MODEL_PATH = "src/models/YOLO/yolo11n_int8.engine"
JSON_PATH = "src/output/vision_data.json"
TEMP_JSON_PATH = "src/output/vision_data_tmp.json"

pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

yolo = YOLO(YOLO_MODEL_PATH, task="detect")
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

if not cap.isOpened():
    raise RuntimeError("카메라를 열 수 없습니다.")

print("q : 종료")
print("l : 현재 YOLO 탐지 결과를 Gemma에게 전달")

while True:
    ret, frame = cap.read()
    key = cv2.waitKey(1) & 0xFF

    if not ret:
        break
    if key == ord("q"):
        break

    # 1. 현재 프레임 YOLO 탐지
    results = yolo.predict(source=frame, conf=0.25, iou=0.5, verbose=False)
    result = results[0]

    # 2. YOLO 결과 화면 출력
    cv2.imshow("YOLO", result.plot())

    # 3. YOLO 탐지 결과를 Dictionary 형태로 변환
    objects = []

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

        objects.append(
            {
                "class": result.names[int(box.cls[0].item())],
                "confidence": round(float(box.conf[0].item()), 3),
                "bbox": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)},
            }
        )

    height, width = frame.shape[:2]
    vision_dict = {"image_width": width, "image_height": height, "objects": objects}

    if key == ord("l"):
        # 4. Dictionary → JSON 파일 저장 (임시 파일로 저장)
        with open(TEMP_JSON_PATH, "w", encoding="utf-8") as file:
            json.dump(vision_dict, file, ensure_ascii=False, indent=4)

        # 5. 임시 파일 작성 완료 후 실제 파일로 교체
        os.replace(TEMP_JSON_PATH, JSON_PATH)
        print(f"JSON 저장 완료: 객체 {len(objects)}개")

cap.release()
cv2.destroyAllWindows()
