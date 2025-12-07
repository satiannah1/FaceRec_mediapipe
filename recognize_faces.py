import cv2
import mediapipe as mp
import json
import os

print("Real-time Face Recognition")
print("-------------------------")

# Load trained model and label map
MODEL_DIR = "models"
model_path = os.path.join(MODEL_DIR, "lbph_model.yml")
label_map_path = os.path.join(MODEL_DIR, "label_map.json")

if not os.path.exists(model_path) or not os.path.exists(label_map_path):
    print("Error: Model not found! Run train_model.py first.")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_path)

with open(label_map_path, 'r') as f:
    label_info = json.load(f)
    label_map = label_info['label_map']

print(f"Loaded model with {label_info['num_persons']} persons:")
for label_id, name in label_map.items():
    print(f"  Label {label_id}: {name}")

# Initialize MediaPipe
mp_face_detection = mp.solutions.face_detection
cap = cv2.VideoCapture(0)

print("\nStarting recognition...")
print("Press 'q' to quit")

with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(frame_rgb)

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                w_box = int(bbox.width * w)
                h_box = int(bbox.height * h)
                
                # Add padding
                x = max(0, x - 20)
                y = max(0, y - 20)
                w_box = min(w_box + 40, w - x)
                h_box = min(h_box + 40, h - y)
                
                face_crop = frame[y:y+h_box, x:x+w_box]
                
                if face_crop.size != 0:
                    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    gray = cv2.resize(gray, (200, 200))
                    
                    # Prediction
                    label, confidence = recognizer.predict(gray)
                    
                    # Lower confidence is better in LBPH
                    name = label_map.get(str(label), "Unknown")
                    
                    # Set color based on confidence
                    if confidence < 70:  # Good match
                        color = (0, 255, 0)
                        status = "Recognized"
                    elif confidence < 100:  # Moderate match
                        color = (0, 255, 255)
                        status = "Maybe"
                    else:  # Poor match
                        color = (0, 0, 255)
                        status = "Unknown"
                    
                    # Draw rectangle and text
                    cv2.rectangle(frame, (x, y), (x+w_box, y+h_box), color, 2)
                    cv2.putText(frame, f"{name}", (x, y-30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    cv2.putText(frame, f"Conf: {confidence:.1f}", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.putText(frame, status, (x, y+h_box+20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Display instructions
        cv2.putText(frame, f"Persons in model: {', '.join(label_map.values())}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow("Face Recognition - Press Q to Quit", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("\nRecognition stopped.")