import cv2
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort
import pkg_resources as pkg

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

tracker = DeepSort(max_age=30, n_init=3)
LMV = ['car', 'motorcycle']
HMV = ['truck', 'bus']

video_path = "C:/Users/valludevicharan/Downloads/traffic.mp4"
cap = cv2.VideoCapture(video_path)

# Line for counting
line_y = 300
in_count = 0
out_count = 0

memory = {}  # track_id -> last y position

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    detections = results.pandas().xyxy[0]

    dets_for_tracker = []
    for _, row in detections.iterrows():
        cls = row['name']
        if cls not in LMV + HMV:
            continue
        x1, y1, x2, y2 = row['xmin'], row['ymin'], row['xmax'], row['ymax']
        conf = row['confidence']
        dets_for_tracker.append([[x1, y1, x2-x1, y2-y1], conf, cls])

    tracks = tracker.update_tracks(dets_for_tracker, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        ltrb = track.to_ltrb()
        x1, y1, x2, y2 = map(int, ltrb)
        cls = track.get_det_class()

        # Find center of vehicle
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # If we have previous y position, check crossing
        if track_id in memory:
            prev_y = memory[track_id]
            # Crossing down
            if prev_y < line_y <= cy:
                in_count += 1
            # Crossing up
            elif prev_y > line_y >= cy:
                out_count += 1

        memory[track_id] = cy

        # Draw vehicle + center
        color = (0, 255, 0) if cls in LMV else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)
        cv2.putText(frame, f"{cls}-{track_id}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw counting line
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (255, 0, 0), 2)

    # Show counts
    cv2.putText(frame, f"IN: {in_count}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {out_count}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Vehicle IN/OUT Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)
