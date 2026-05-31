import pyttsx3
import time

engine = pyttsx3.init()
engine.say("Hello yes")
engine.runAndWait()

engine.stop()
time.sleep(1)

engine = pyttsx3.init()
engine.say("Yes")
engine.runAndWait()