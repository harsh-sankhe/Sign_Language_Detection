import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math
import time
last_spoken_time = time.time()
last_capture_time = time.time()
word_count = 0
import pyttsx3
def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate',150)
    engine.say(text)
    engine.runAndWait()

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
classifier = Classifier("D:\\second\\sign lang 3\\keras_model.h5" , "D:\\second\\sign lang 3\\labels.txt")
offset = 20
imgSize = 300
counter = 0

labels = ["Hello","I love you","No","Okay","Please","Thank you","Yes"]

sentence = ""
last_prediction = ""
stable_count = 0
required_stable_frames = 5

while True:
    success, img = cap.read()
    imgOutput = img.copy()
    hands, img = detector.findHands(img)
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8)*255

        imgCrop = img[y-offset:y + h + offset, x-offset:x + w + offset]
        imgCropShape = imgCrop.shape

        aspectRatio = h / w

        if aspectRatio > 1:
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            imgResizeShape = imgResize.shape
            wGap = math.ceil((imgSize-wCal)/2)
            imgWhite[:, wGap: wCal + wGap] = imgResize
            prediction, index = classifier.getPrediction(imgWhite, draw=False)

            current_word = labels[index]
            current_time = time.time()

            # Step 1: Stability check
            if current_word == last_prediction:
                stable_count += 1
            else:
                stable_count = 1   # start fresh

            # Step 2: Capture when stable
            if stable_count >= required_stable_frames:

                if current_time - last_capture_time > 1:

                    sentence += current_word + " "
                    word_count += 1

                    print("Captured:", current_word)
            
                    last_capture_time = current_time   
                    stable_count = 0  
            
# Step 3: update last prediction
            last_prediction = current_word
           

            if word_count == 7:

               print("Sentence:", sentence)

               speak(sentence)

               sentence = ""
               word_count = 0

            display_text = sentence
            cv2.putText(imgOutput, display_text, (50,50),
                        cv2.FONT_HERSHEY_COMPLEX,1,(255,0,0),2)
            print(prediction, index)

        else:
            k = imgSize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            imgResizeShape = imgResize.shape
            hGap = math.ceil((imgSize - hCal) / 2)
            imgWhite[hGap: hCal + hGap, :] = imgResize
            prediction , index = classifier.getPrediction(imgWhite, draw= False)
            current_word = labels[index]
            current_time = time.time()

                   # Step 1: Stability check
            if current_word == last_prediction:
                stable_count += 1
            else:
                stable_count = 1   # start fresh

# Step 2: Capture when stable
            if stable_count >= required_stable_frames:

                if current_time - last_capture_time > 1:

                    sentence += current_word + " "
                    word_count += 1
            
                    print("Captured:", current_word)

                    last_capture_time = current_time  
                    stable_count = 0  

# Step 3: update last prediction
            last_prediction = current_word



            if word_count == 7:

               print("Sentence:", sentence)

               speak(sentence)

               sentence = ""
               word_count = 0
            display_text = sentence
            cv2.putText(imgOutput, display_text, (50,50),
                        cv2.FONT_HERSHEY_COMPLEX,1,(255,0,0),2)

       
        cv2.rectangle(imgOutput,(x-offset,y-offset-70),(x -offset+400, y - offset+60-50),(0,255,0),cv2.FILLED)  

        cv2.putText(imgOutput,labels[index],(x,y-30),cv2.FONT_HERSHEY_COMPLEX,2,(0,0,0),2) 
        cv2.rectangle(imgOutput,(x-offset,y-offset),(x + w + offset, y+h + offset),(0,255,0),4)   

        cv2.imshow('ImageCrop', imgCrop)
        cv2.imshow('ImageWhite', imgWhite)
    else:
        last_prediction = ""
        stable_count = 0
    cv2.imshow('Image', imgOutput)
    key = cv2.waitKey(10)

    if key == ord('c'):
      sentence = ""
      last_prediction = ""
      
    