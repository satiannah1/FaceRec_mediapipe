import cv2
import os
import mediapipe as mp
import json

# Create datasets directory
os.makedirs("datasets", exist_ok=True)

print("Face Collection Script")
print("---------------------")

name = input("Enter person's name: ").strip()
SAVE_DIR = f"datasets/{name}"
os.makedirs(SAVE_DIR, exist_ok=True)

mp_face = mp.solutions.face_detection
cap = cv2.VideoCapture(0)
count = 0

print(f"Collecting images for {name}. Press 'q' to quit or wait for 100 images.")

with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
    while cap.isOpened() and count < 100:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                h, w, _ = frame.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                w_box = int(bbox.width * w)
                h_box = int(bbox.height * h)

                # Add padding and ensure within bounds
                x = max(0, x - 20)
                y = max(0, y - 20)
                w_box = min(w_box + 40, w - x)
                h_box = min(h_box + 40, h - y)

                face = frame[y:y+h_box, x:x+w_box]

                if face.size > 0:
                    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                    # Resize for consistency
                    gray = cv2.resize(gray, (200, 200))
                    img_path = f"{SAVE_DIR}/{count:03d}.jpg"
                    cv2.imwrite(img_path, gray)
                    count += 1

                    cv2.rectangle(frame, (x, y), (x+w_box, y+h_box), (0, 255, 0), 2)
                    cv2.putText(frame, f"Saved: {count}/100", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, f"Collecting: {name}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Face Capture - Press Q to Quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print(f"\nCompleted! {count} images saved for {name} in '{SAVE_DIR}'")