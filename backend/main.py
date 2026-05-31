import base64
import cv2
import numpy as np
import math
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from cvzone.HandTrackingModule import HandDetector
import tensorflow as tf
import os

app = FastAPI()

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and variables
detector = HandDetector(maxHands=1)
# Using absolute paths for models
MODEL_PATH = r"d:\second\sign lang 3\keras_model.h5"
LABELS_PATH = r"d:\second\sign lang 3\labels.txt"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Dynamically load labels
labels = []
try:
    with open(LABELS_PATH, 'r') as f:
        for line in f.readlines():
            # Support both format: '0 Hello' and 'Hello'
            parts = line.strip().split(' ', 1)
            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1])
            else:
                labels.append(line.strip())
except Exception as e:
    print("Error loading labels:", e)
    labels = ["Hello","I love you","No","Okay","Please","Thank you","Yes"]

offset = 20
imgSize = 300

# Stateful logic for stability
state = {
    "last_prediction": "",
    "stable_count": 0,
    "required_stable_frames": 3
}

class FrameData(BaseModel):
    image_base64: str
    debug: bool = False

@app.post("/predict")
async def predict(data: FrameData):
    try:
        # Decode base64 image
        encoded_data = data.image_base64.split(',')[1] if ',' in data.image_base64 else data.image_base64
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image data")

        # CRITICAL FIX: The model was trained using cv2.VideoCapture(0) which defaults to 640x480.
        # If the frontend sends a higher resolution (like 1080p), the Mediapipe skeleton lines 
        # will be drawn much thinner relative to the hand, and the 20px offset will represent 
        # much less padding. We MUST resize to 640x480 before drawing to match training data exactly!
        img = cv2.resize(img, (640, 480))

        # The model was trained on images WITH the mediapipe skeleton drawn on them!
        # We must set draw=True so the skeleton is added to the image before cropping.
        hands, img = detector.findHands(img, draw=True)
        
        if not hands:
            state["last_prediction"] = ""
            state["stable_count"] = 0
            return {"word": None, "confidence": 0, "stable": False}
            
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # Exact preprocessing as requested
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        
        y1, y2 = max(0, y - offset), min(img.shape[0], y + h + offset)
        x1, x2 = max(0, x - offset), min(img.shape[1], x + w + offset)
        
        imgCrop = img[y1:y2, x1:x2]
        if imgCrop.shape[0] == 0 or imgCrop.shape[1] == 0:
            return {"word": None, "confidence": 0, "stable": False}
            
        aspectRatio = h / w

        try:
            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wGap + wCal] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hGap + hCal, :] = imgResize
        except Exception as e:
            print("Error resizing image:", e)
            return {"word": None, "confidence": 0, "stable": False}

        # Encode debug image if requested
        debug_image_b64 = None
        if data.debug:
            _, buffer = cv2.imencode('.jpg', imgWhite)
            debug_image_b64 = base64.b64encode(buffer).decode('utf-8')

        # Exact cvzone Classifier preprocessing
        imgWhite_resized = cv2.resize(imgWhite, (224, 224))
        image_array = np.asarray(imgWhite_resized)
        normalized_image_array = (image_array.astype(np.float32) / 127.0) - 1
        model_data = np.expand_dims(normalized_image_array, axis=0)

        prediction_array = model.predict(model_data, verbose=0)[0]
        index = int(np.argmax(prediction_array))
        confidence = float(prediction_array[index])
        
        # Debug logging (Mandatory)
        print("Predicted index:", index)
        print("Confidence:", confidence)

        current_word = labels[index]

        # Stability & Confidence logic (Mimicking test.py which had no confidence filter)
        if current_word == state["last_prediction"]:
            state["stable_count"] += 1
        else:
            state["stable_count"] = 1
            state["last_prediction"] = current_word

        is_stable = state["stable_count"] >= state["required_stable_frames"]
        
        # Reset stable count after achieving stability to act as a 'cooldown'
        if is_stable:
            state["stable_count"] = 0
            # Keep last_prediction so we can still track runs, but we emit a stable true
            
        return {
            "word": current_word,
            "confidence": confidence,
            "stable": is_stable,
            "debug_image": debug_image_b64
        }

    except Exception as e:
        print("Prediction error:", e)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

