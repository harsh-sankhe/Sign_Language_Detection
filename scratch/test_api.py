import requests
import cv2
import base64
import json
import time

cap = cv2.VideoCapture(0)
success, img = cap.read()
if not success:
    print("Could not read from camera")
    exit()

_, buffer = cv2.imencode('.jpg', img)
b64 = base64.b64encode(buffer).decode('utf-8')

payload = {
    "image_base64": b64,
    "debug": True
}

start = time.time()
res = requests.post("http://127.0.0.1:8000/predict", json=payload)
print("Time:", time.time() - start)
print(res.status_code)
print(res.json())
