from ultralytics import YOLO
import cv2
import os
import time
import random

# Load trained model
model = YOLO("best.pt")

# Folder with unseen images
IMAGE_DIR = "test_images_stream"

# Load and shuffle images
images = [os.path.join(IMAGE_DIR, f) for f in os.listdir(IMAGE_DIR)
          if f.lower().endswith((".jpg", ".png", ".jpeg", ".webp", ".avif"))]

random.shuffle(images)

print("Press 'q' to quit")

for img_path in images:
    img = cv2.imread(img_path)
    if img is None:
        continue

    # Run classification
    results = model.predict(img, imgsz=224, verbose=False)
    r = results[0]

    class_id = r.probs.top1
    conf = r.probs.top1conf
    class_name = r.names[class_id]

    label = f"{class_name.upper()} ({conf:.2f})"

    # Overlay prediction
    cv2.putText(
        img,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Unseen Image Classification Demo", img)

    key = cv2.waitKey(3000)  # 3 seconds per image
    if key & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()