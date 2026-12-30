# TODO: Section 6 "Vision-LLM Multimodal Systems" Project
# 터미널에서 실행: python final_vision.py
"""Final Project 1/2: 카메라를 보다가 사람이 새로 나타나면 그 장면을 저장한다."""
import cv2
import json
import os

from ultralytics import YOLO


YOLO_MODEL_PATH = "src/models/YOLO/yolo11n_int8.engine"
JSON_PATH = "src/output/final_scene.json"
IMAGE_PATH = "src/output/final_scene.jpg"
TEMP_JSON_PATH = "src/output/final_scene_tmp.json"
TEMP_IMAGE_PATH = "src/output/final_scene_tmp.jpg"

TARGET_CLASS = "person"   # 이벤트로 볼 객체
APPEAR_FRAMES = 10        # 이만큼 연속으로 보이면 "나타남"
LEAVE_FRAMES = 60         # 이만큼 연속으로 안 보이면 "사라짐"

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


def save_scene(frame, vision_dict):
    with open(TEMP_JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(vision_dict, file, ensure_ascii=False, indent=4)

    small = cv2.resize(frame, (640, 360))   # Gemma가 읽을 이미지는 작아도 충분하다

    if not cv2.imwrite(TEMP_IMAGE_PATH, small):
        raise RuntimeError("이미지 저장에 실패했습니다.")

    # 다른 프로그램은 이미지가 바뀌는 것을 신호로 쓰므로 이미지를 마지막에 교체한다
    os.replace(TEMP_JSON_PATH, JSON_PATH)
    os.replace(TEMP_IMAGE_PATH, IMAGE_PATH)


yolo = YOLO(YOLO_MODEL_PATH, task="detect")
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

if not cap.isOpened():
    raise RuntimeError("카메라를 열 수 없습니다.")

print(f"q : 종료 / l : 지금 장면 전달 / {TARGET_CLASS}이(가) 나타나면 자동 전달")

seen = 0
missing = 0
present = False

while True:
    ret, frame = cap.read()

    if not ret:
        break

    result = yolo.predict(source=frame, conf=0.4, iou=0.5, verbose=False)[0]
    cv2.imshow("Final Project", result.plot())
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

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

    # 이벤트 감지: 대상이 새로 나타났는가
    if any(obj["class"] == TARGET_CLASS for obj in objects):
        seen += 1
        missing = 0
    else:
        seen = 0
        missing += 1

    appeared = not present and seen >= APPEAR_FRAMES

    if appeared:
        present = True
    elif present and missing >= LEAVE_FRAMES:
        present = False

    if appeared or key == ord("l"):
        save_scene(frame, vision_dict)
        print(f"장면 전달: 객체 {len(objects)}개")

cap.release()
cv2.destroyAllWindows()
