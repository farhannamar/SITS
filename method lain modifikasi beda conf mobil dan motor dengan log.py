import cv2
import os
import time
import numpy as np
import logging
from ultralytics import YOLO
import supervision as sv
from openpyxl import load_workbook
from datetime import datetime

# ================== PATH FILE ==================
excel_path = "D:/RISET/2026/PDP LPPM - Traffic Flow Prediction for Smart City - ISITIA/ICICOS/Dataset/PTZ/11.02.2026/13.00-14.00/count_yolov26.xlsx"
base_path = r"D:/RISET/2026/PDP LPPM - Traffic Flow Prediction for Smart City - ISITIA/ICICOS/Dataset/PTZ/11.02.2026/13.00-14.00/"

# ================== LOGGING (SAME DIR AS EXCEL) ==================
log_dir = os.path.dirname(excel_path)
os.makedirs(log_dir, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = os.path.join(log_dir, f"yolo_tracking_{timestamp}.log")

logging.basicConfig(
    filename=log_file,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logging.info("===== START YOLO TRACKING SESSION =====")

# ================== KONFIGURASI ==================
MODEL_PATH = "yolo26m.pt"
IOU_THRESHOLD = 0.5

MOTOR_CONFIDENCE = 0.5
MOBIL_CONFIDENCE = 0.6
BUS_TRUCK_CONFIDENCE = 0.7

TARGET_CLASS_IDS = [2, 3, 5, 7]
CLASS_NAMES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

# ================== ZONA ==================
polygon_points = [(400, 500), (1520, 500), (1700, 950), (200, 950)]
zone_polygon = np.array(polygon_points, dtype=np.int32)

# ================== EXCEL ==================
wb = load_workbook(excel_path)
ws = wb.active
current_row = ws.max_row + 1
if current_row < 3:
    current_row = 3

model = YOLO(MODEL_PATH)

# ================== LOOP VIDEO ==================
for i in range(6,12):
    video_name = f"video_{i:03d}.mp4"
    video_path = os.path.join(base_path, video_name)

    if not os.path.exists(video_path):
        msg = f"Video tidak ditemukan: {video_path}"
        print(msg)
        logging.warning(msg)
        continue

    msg = f"Memproses {video_name}"
    print(f"\n{msg}...")
    logging.info(msg)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = sv.ByteTrack(
        track_activation_threshold=0.25,
        lost_track_buffer=50,
        minimum_matching_threshold=0.65,
        frame_rate=fps
    )

    zone = sv.PolygonZone(polygon=zone_polygon)
    counted_ids = set()
    total_counts = {cid: 0 for cid in TARGET_CLASS_IDS}

    start_time = time.time()
    frame_count = 0
    last_progress = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        results = model(frame, conf=0.35, iou=IOU_THRESHOLD, imgsz=640, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # ================== FILTER ==================
        filtered = []
        for idx in range(len(detections)):
            class_id = int(detections.class_id[idx])
            conf = detections.confidence[idx]

            if class_id == 3:
                if conf >= MOTOR_CONFIDENCE:
                    filtered.append((detections.xyxy[idx], conf, class_id))

            elif class_id in [2, 5, 7]:
                if conf >= MOBIL_CONFIDENCE:
                    filtered.append((detections.xyxy[idx], conf, class_id))

        if filtered:
            new_xyxy = np.array([f[0] for f in filtered])
            new_conf = np.array([f[1] for f in filtered])
            new_class = np.array([f[2] for f in filtered])
            detections = sv.Detections(xyxy=new_xyxy, confidence=new_conf, class_id=new_class)
        else:
            detections = sv.Detections.empty()

        # ================== NMS ==================
        if len(detections) > 0:
            detections = detections.with_nms(threshold=0.4)

        # ================== TRACKER ==================
        detections = tracker.update_with_detections(detections)

        # ================== COUNTING ==================
        if detections.tracker_id is not None and len(detections) > 0:
            for idx, (tid, cid) in enumerate(zip(detections.tracker_id, detections.class_id)):
                cid = int(cid)
                if tid is None or cid not in TARGET_CLASS_IDS:
                    continue

                if zone.trigger(detections[[idx]]):
                    if tid not in counted_ids:
                        total_counts[cid] += 1
                        counted_ids.add(tid)

                        if total_counts[cid] % 10 == 0:
                            msg = f"[COUNT] {CLASS_NAMES[cid]} | ID:{tid} | Total: {total_counts[cid]}"
                            print("  " + msg)
                            logging.info(msg)

        # ================== PROGRESS ==================
        progress = int((frame_count / total_frames) * 100)
        if progress != last_progress and progress % 10 == 0:
            msg = f"Progress {video_name}: {progress}% | Motor: {total_counts[3]} | Car: {total_counts[2]}"
            print(msg)
            logging.info(msg)
            last_progress = progress

    cap.release()
    processing_time = time.time() - start_time

    motor = total_counts[3]
    car   = total_counts[2]
    bus   = total_counts[5]
    truck = total_counts[7]

    final_msg = (
        f"FINAL COUNT - {video_name} | "
        f"Motor: {motor} | Car: {car} | Bus: {bus} | Truck: {truck} | "
        f"Total: {motor+car+bus+truck} | Time: {processing_time:.2f}s | "
        f"FPS: {frame_count/processing_time:.2f}"
    )

    print(f"\n{'='*60}")
    print(final_msg)
    print(f"{'='*60}")

    logging.info(final_msg)

    # ================== SIMPAN EXCEL ==================
    ws.cell(row=current_row, column=1, value=motor)
    ws.cell(row=current_row, column=2, value=car)
    ws.cell(row=current_row, column=3, value=bus)
    ws.cell(row=current_row, column=4, value=truck)
    ws.cell(row=current_row, column=5, value=video_name)
    ws.cell(row=current_row, column=6, value=processing_time)
    ws.cell(row=current_row, column=7, value=frame_count/processing_time)

    current_row += 1

wb.save(excel_path)

logging.info("===== END SESSION =====")
print("\n✅ Semua hasil disimpan ke Excel & log file.")
print(f"📄 Log file: {log_file}")