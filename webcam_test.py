# pip install ultralytics opencv-python
from ultralytics import YOLO
import cv2, time

MODEL_PATH = "./best(1).pt"
IMGSZ = 224

model = YOLO(MODEL_PATH)
names = model.names

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Webcam not found")

t0, frames = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Run classification on the BGR frame (Ultralytics accepts numpy arrays)
    res = model.predict(source=frame, imgsz=IMGSZ, verbose=False)[0]
    top1 = int(res.probs.top1)
    conf = float(res.probs.top1conf)
    label = f"{names[top1]}  {conf:.2f}"

    # Draw overlay
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("YOLOv8-cls | webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
