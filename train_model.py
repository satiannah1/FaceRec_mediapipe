import cv2
import os
import numpy as np
import json
from datetime import datetime

print("LBPH Model Training Script")
print("-------------------------")

DATASET_DIR = "datasets"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()
images = []
labels = []
label_map = {}
label_id = 0

print("Loading dataset...")

# Get all person directories
persons = [d for d in os.listdir(DATASET_DIR) 
           if os.path.isdir(os.path.join(DATASET_DIR, d))]
persons.sort()

if not persons:
    print("Error: No datasets found! Run collect_faces.py first.")
    exit()

for person in persons:
    person_path = os.path.join(DATASET_DIR, person)
    image_files = [f for f in os.listdir(person_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    if not image_files:
        print(f"Warning: No images found for {person}")
        continue
    
    label_map[label_id] = person
    print(f"  Processing {person} ({len(image_files)} images) -> Label {label_id}")
    
    for img_file in image_files:
        img_path = os.path.join(person_path, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            # Resize for consistency
            img = cv2.resize(img, (200, 200))
            images.append(img)
            labels.append(label_id)
    
    label_id += 1

if not images:
    print("Error: No images to train!")
    exit()

print(f"\nTraining on {len(images)} images from {len(label_map)} persons...")
recognizer.train(images, np.array(labels))

# Save model
model_path = os.path.join(MODEL_DIR, "lbph_model.yml")
label_map_path = os.path.join(MODEL_DIR, "label_map.json")
recognizer.save(model_path)

# Save label map with timestamp
label_info = {
    'label_map': label_map,
    'created_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    'num_persons': len(label_map),
    'total_images': len(images)
}

with open(label_map_path, 'w') as f:
    json.dump(label_info, f, indent=4)

print(f"\nTraining complete!")
print(f"  - Model saved: {model_path}")
print(f"  - Label map saved: {label_map_path}")
print(f"  - Persons trained: {list(label_map.values())}")