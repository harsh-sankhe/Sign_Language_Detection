# Real-Time Sign Language Translator

A stunning real-time sign language detection and text-to-speech web application. 

This project uses a custom-trained Keras model (via Teachable Machine) alongside `cvzone` and `mediapipe` for highly accurate hand-tracking and gesture classification. It features a modern, glassmorphism web interface that translates gestures into sentences and speaks them out loud.

## Features
- **Real-Time Detection**: Extremely fast hand-tracking and inference.
- **Dynamic Word Building**: Uses stability filtering to cleanly build sentences without stuttering.
- **Text-to-Speech**: Automatically speaks the sentence aloud when a pause is detected, complete with avatar animations.
- **Debug Mode**: Toggle the debug view on the frontend to instantly see the perfectly cropped and normalized backend input.
- **Premium UI**: Custom-built frontend using modern vanilla CSS for maximum speed and aesthetics.

## Project Structure
- `/backend`: The FastAPI server that handles the heavy lifting of running the TensorFlow model.
- `/frontend`: The HTML/CSS/JS files for the gorgeous web interface.
- `test.py`: A legacy local-only test script.
- `keras_model.h5` & `labels.txt`: Your exported Keras model weights and labels.

## Installation

1. **Clone the repository**
2. **Create a virtual environment (Optional but recommended)**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```
3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the App

### 1. Start the Backend Server
Open a terminal, navigate to the `backend` folder, and run the FastAPI server:
```bash
cd backend
python main.py
```
The server will start running on `http://127.0.0.1:8000`.

### 2. Open the Frontend
Since the frontend uses standard vanilla Web APIs, you can simply open `frontend/index.html` in your browser. For the best experience, you can also serve it using an extension like VSCode Live Server.

Once opened:
1. Click **Start Camera**.
2. Perform your sign language gestures.
3. The app will detect stable signs, build a sentence, and automatically speak it aloud after a short pause!

## Troubleshooting
- **Model not detecting correctly**: Make sure you are well-lit and your hand is fully in frame. The application enforces a strict `640x480` capture resolution internally to perfectly match standard OpenCV training conditions.
- **Camera not starting**: Ensure your browser has granted camera permissions to the webpage.
