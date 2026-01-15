from ultralytics import YOLO
import cv2

model = YOLO("best.pt")
cap = cv2.VideoCapture(1) #change to your camera index if needed
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # Define ROI (center box)
    box_size = 200
    x1 = w//2 - box_size//2
    y1 = h//2 - box_size//2
    x2 = w//2 + box_size//2
    y2 = h//2 + box_size//2

    roi = frame[y1:y2, x1:x2]

    # Run classification on ROI only
    results = model.predict(roi, imgsz=224, verbose=False)
    r = results[0]

    class_id = r.probs.top1
    conf = r.probs.top1conf
    label = f"{r.names[class_id]} ({conf:.2f})"

    # Draw ROI box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Trash Classification (ROI)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
