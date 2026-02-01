import os

# Define the project structure and file contents
project_name = "boil_detector"
files = {
    "data_scraper.py": """# Script to populate dataset
import os, requests
from duckduckgo_search import DDGS

def download_images(query, label, max_images=100):
    path = f"dataset/{label}"
    os.makedirs(path, exist_ok=True)
    with DDGS() as ddgs:
        results = ddgs.images(query, max_results=max_images)
        for i, res in enumerate(results):
            try:
                img = requests.get(res['image'], timeout=5).content
                with open(f"{path}/{label}_{i}.jpg", 'wb') as f: f.write(img)
            except: continue
    print(f"Downloaded {label}")

download_images("pot of water boiling over", "boiling", 100)
download_images("pot of water stove", "not_boiling", 100)
""",

    "train_and_convert.py": """# Script to train and quantize for Pi Zero
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (128, 128)
base_model = tf.keras.applications.MobileNetV2(input_shape=(128,128,3), include_top=False, alpha=0.35)
model = models.Sequential([
    layers.Rescaling(1./127.5, offset=-1, input_shape=(128,128,3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# Note: Add model.fit() here once dataset is ready

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
with open('boil_model.tflite', 'wb') as f:
    f.write(converter.convert())
print("Model boil_model.tflite generated.")
""",

    "pi_deploy.py": """# Run this on your Raspberry Pi Zero
import cv2
import numpy as np
from tflite_runtime.interpreter import Interpreter

interpreter = Interpreter(model_path="boil_model.tflite")
interpreter.allocate_tensors()
input_idx = interpreter.get_input_details()[0]['index']
output_idx = interpreter.get_output_details()[0]['index']

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret: break
    img = cv2.resize(frame, (128, 128)).astype(np.float32)
    interpreter.set_tensor(input_idx, np.expand_dims(img, axis=0))
    interpreter.invoke()
    score = interpreter.get_tensor(output_idx)[0][0]
    print("BOILING" if score > 0.5 else "Safe")
"""
}

# Create folders and files
os.makedirs(f"{project_name}/dataset", exist_ok=True)
for filename, content in files.items():
    with open(os.path.join(project_name, filename), "w") as f:
        f.write(content)

print(f"Project '{project_name}' created successfully. Open this folder in VS Code.")