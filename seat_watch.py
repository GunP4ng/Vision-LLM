"""자리 찾기 1/2: 카메라로 의자, 사람, 짐을 찾아 자리마다 상태를 JSON 파일로 저장한다."""
import cv2
import json
import os
import time

from ultralytics import YOLO


YOLO_MODEL_PATH = "src/models/YOLO/yolo11s.pt"   # yolo11n은 가방을 잘 못 찾아서 한 단계 큰 모델을 쓴다
JSON_PATH = "src/output/seat_data.json"
TEMP_JSON_PATH = "src/output/seat_data_tmp.json"

# COCO 클래스 번호
PERSON = 0
CHAIR = 56
ITEMS = {24: "가방", 26: "가방", 28: "캐리어", 25: "우산", 63: "노트북", 73: "책", 41: "컵", 39: "물병", 67: "휴대폰"}

CONFIDENCE = 0.3
PERSON_CONFIDENCE = 0.5   # 빈 의자를 사람으로 잘못 볼 때가 있어서 사람은 기준을 높인다
IOU_THRESHOLD = 0.3   # 바로 전 화면의 의자와 이만큼 겹치면 같은 의자로 본다
SHOW_FRAMES = 10      # 물체가 이만큼 보여야 화면에 표시한다
HOLD_SECONDS = 1      # 물체를 잠깐 놓쳐도 이만큼은 그대로 표시한다
NEW_FRAMES = 20       # 의자가 이만큼 보이면 번호를 붙인다
LOST_SECONDS = 5      # 의자가 이만큼 안 보이면 자리를 지운다
SIT_SECONDS = 3       # 사람이 이만큼 있어야 앉은 것으로 본다 (지나가는 사람 제외)
LEAVE_SECONDS = 3     # 이만큼 안 보여야 사라진 것으로 본다 (YOLO가 잠깐 놓치는 것 무시)
CHANGE_SECONDS = 2    # 새 상태가 이만큼 이어져야 화면의 상태를 바꾼다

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


# 4일차에 만든 IoU 계산 함수
def calculate_iou(bbox_a, bbox_b):
    xa_1, ya_1, xa_2, ya_2 = bbox_a
    xb_1, yb_1, xb_2, yb_2 = bbox_b

    intersection_x1 = max(xa_1, xb_1)
    intersection_y1 = max(ya_1, yb_1)
    intersection_x2 = min(xa_2, xb_2)
    intersection_y2 = min(ya_2, yb_2)

    w = max(0, intersection_x2 - intersection_x1)
    h = max(0, intersection_y2 - intersection_y1)
    intersection_area = w * h

    area_a = (xa_2 - xa_1) * (ya_2 - ya_1)
    area_b = (xb_2 - xb_1) * (yb_2 - yb_1)
    union_area = area_a + area_b - intersection_area

    if union_area == 0:
        return 0

    return intersection_area / union_area


def track_objects(tracks, objects, now):
    """바로 전 화면의 물체와 IoU로 이어서, YOLO가 잠깐 놓치거나 잘못 본 것 때문에 화면이 깜빡이지 않게 한다."""
    objects = list(objects)

    for track in tracks:
        same_class = [obj for obj in objects if obj["class_id"] == track["class_id"]]

        if same_class:
            best = max(same_class, key=lambda obj: calculate_iou(track["bbox"], obj["bbox"]))

            if calculate_iou(track["bbox"], best["bbox"]) >= IOU_THRESHOLD:
                objects.remove(best)

                # FPS 표시처럼 이전 값과 섞어서 떨리지 않게 한다
                track["bbox"] = [0.7 * old + 0.3 * new for old, new in zip(track["bbox"], best["bbox"])]
                track["confidence"] = 0.9 * track["confidence"] + 0.1 * best["confidence"]
                track["frames"] += 1
                track["last_seen"] = now

    tracks[:] = [track for track in tracks if now - track["last_seen"] <= HOLD_SECONDS]

    for obj in objects:
        # 이미 이어진 물체와 겹치면 같은 물체를 두 번 찾은 것이다
        if not any(
            track["class_id"] == obj["class_id"] and calculate_iou(track["bbox"], obj["bbox"]) >= IOU_THRESHOLD
            for track in tracks
        ):
            tracks.append({**obj, "frames": 1, "last_seen": now})

    return [track for track in tracks if track["frames"] >= SHOW_FRAMES]


def is_on_seat(bbox, seat_bbox, margin):
    """물체의 가운데가 의자의 좌우 범위 안에 있고, 위아래로도 의자와 만나는지 확인한다."""
    x1, y1, x2, y2 = seat_bbox
    center_x = (bbox[0] + bbox[2]) / 2
    margin = (x2 - x1) * margin

    # 책상 위 물건도 포함하도록 의자 위쪽으로 의자 높이만큼 더 본다
    return x1 - margin <= center_x <= x2 + margin and bbox[1] < y2 and bbox[3] > y1 - (y2 - y1)


def update_seats(seats, chairs, people, items, now):
    """이번 화면의 탐지 결과로 자리 목록을 고친다."""
    chairs = list(chairs)

    # 1. 바로 전 화면의 자리와 IoU가 가장 큰 의자를 짝짓는다. 카메라가 움직여도 이렇게 따라간다
    for seat in seats:
        seat["person"] = any(is_on_seat(bbox, seat["bbox"], -0.15) and bbox[3] > seat["bbox"][1] for bbox in people)

        if chairs:
            best = max(chairs, key=lambda bbox: calculate_iou(seat["bbox"], bbox))
            iou = calculate_iou(seat["bbox"], best)

            if iou >= IOU_THRESHOLD:
                chairs.remove(best)
                seat["frames"] += 1
                seat["last_seen"] = now

                # 사람에게 가려져 일부만 보이는 의자로는 네모를 바꾸지 않는다
                if not seat["person"] or iou >= 0.6:
                    seat["bbox"] = best

        if seat["person"]:
            seat["last_seen"] = now   # 사람이 의자를 가린 것이므로 기다린다

    # 2. 안 보이는 자리는 지우고, 새로 보이는 의자는 추가한다
    seats[:] = [seat for seat in seats if now - seat["last_seen"] <= LOST_SECONDS]

    for bbox in chairs:
        seats.append(
            {
                "number": None, "bbox": bbox, "frames": 1, "last_seen": now, "person": False,
                "person_start": None, "person_last": None, "items": {}, "bag_start": None, "status": "empty",
                "new_status": "empty", "new_start": now,
            }
        )

    # 3. 왼쪽부터 번호를 붙인다
    for seat in sorted(seats, key=lambda seat: seat["bbox"][0]):
        if seat["number"] is None and seat["frames"] >= NEW_FRAMES:
            used = [other["number"] for other in seats]
            seat["number"] = min(number for number in range(1, 100) if number not in used)

    # 4. 짐마다 가장 가까운 자리를 찾는다
    for name, bbox in items:
        near = [seat for seat in seats if is_on_seat(bbox, seat["bbox"], 0.3)]

        if near:
            center_x = (bbox[0] + bbox[2]) / 2
            seat = min(near, key=lambda seat: abs(center_x - (seat["bbox"][0] + seat["bbox"][2]) / 2))
            seat["items"][name] = now

    # 5. 자리마다 상태를 정한다
    for seat in seats:
        if seat["person"]:
            if seat["person_start"] is None:
                seat["person_start"] = now
            seat["person_last"] = now
        elif seat["person_last"] is not None and now - seat["person_last"] > LEAVE_SECONDS:
            seat["person_start"] = None

        seat["items"] = {name: last for name, last in seat["items"].items() if now - last <= LEAVE_SECONDS}

        if seat["person_start"] is not None and seat["person_last"] - seat["person_start"] >= SIT_SECONDS:
            new_status = "used"
        elif seat["items"]:
            new_status = "bag"
        else:
            new_status = "empty"

        if new_status != seat["new_status"]:
            seat["new_status"] = new_status
            seat["new_start"] = now

        # 새 상태가 계속 이어질 때만 바꾼다 (상태가 휙휙 바뀌는 것 방지)
        if new_status != seat["status"] and now - seat["new_start"] >= CHANGE_SECONDS:
            seat["status"] = new_status
            seat["bag_start"] = seat["new_start"]


yolo = YOLO(YOLO_MODEL_PATH, task="detect")
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

if not cap.isOpened():
    raise RuntimeError("카메라를 열 수 없습니다.")

print("q : 종료")

COLORS = {"used": (0, 0, 255), "bag": (0, 200, 255), "empty": (0, 200, 0)}
tracks = []
seats = []
last_saved = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # 1. YOLO 탐지 (의자, 사람, 짐만)
    result = yolo.predict(source=frame, conf=CONFIDENCE, iou=0.5, classes=[PERSON, CHAIR, *ITEMS], verbose=False)[0]
    now = time.perf_counter()

    objects = []

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())

        if class_id == PERSON and confidence < PERSON_CONFIDENCE:
            continue

        objects.append(
            {
                "class_id": class_id,
                "class": result.names[class_id],
                "confidence": confidence,
                "bbox": box.xyxy[0].cpu().tolist(),
            }
        )

    # 2. 전 화면의 물체와 잇고 의자, 사람, 짐으로 나눈다
    shown = track_objects(tracks, objects, now)
    chairs = [obj["bbox"] for obj in shown if obj["class_id"] == CHAIR]
    people = [obj["bbox"] for obj in shown if obj["class_id"] == PERSON]
    items = [(ITEMS[obj["class_id"]], obj["bbox"]) for obj in shown if obj["class_id"] in ITEMS]

    # 3. 자리 상태 갱신
    update_seats(seats, chairs, people, items, now)

    # 4. 화면 출력과 JSON에 넣을 Dictionary 만들기
    seat_list = []

    for obj in shown:
        x1, y1, x2, y2 = map(int, obj["bbox"])
        text = f"{obj['class']} {obj['confidence']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 160, 0), 2)
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + 13 * len(text), y1), (255, 160, 0), -1)
        cv2.putText(frame, text, (x1 + 3, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

    for seat in seats:
        if seat["number"] is None:
            continue

        seconds = int(now - seat["bag_start"]) if seat["status"] == "bag" else 0
        text = f"{seat['number']} {seat['status']}"

        if seat["status"] == "bag":
            text += f" {seconds // 60}:{seconds % 60:02d}"

        x1, y1, x2, y2 = map(int, seat["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[seat["status"]], 4)
        cv2.rectangle(frame, (x1, y2 - 40), (x1 + 20 * len(text), y2), COLORS[seat["status"]], -1)
        cv2.putText(frame, text, (x1 + 5, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

        seat_list.append(
            {"number": seat["number"], "status": seat["status"], "bag_seconds": seconds, "items": sorted(seat["items"])}
        )

    cv2.imshow("Seat Watch", frame)

    # 5. 1초마다 JSON 파일로 저장 (임시 파일에 쓴 뒤 교체)
    if now - last_saved >= 1:
        with open(TEMP_JSON_PATH, "w", encoding="utf-8") as file:
            json.dump({"seats": sorted(seat_list, key=lambda seat: seat["number"])}, file, ensure_ascii=False, indent=4)

        os.replace(TEMP_JSON_PATH, JSON_PATH)
        last_saved = now

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
