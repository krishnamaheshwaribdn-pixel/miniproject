# Chatbot gesture typing

The gesture panel uses a YOLO11n hand detector (`models\yolo11n_hand_best.pt`) to locate hands, followed by a classifier trained from the local `dataset - Gesture Speech` folder and webcam samples. It types lowercase letters `a`, `b`, and `c`; the extra `nothing` class is used internally to reject background frames. Other folders in the dataset are ignored. The dataset trains the classifier, not the YOLO detector. The hand detector is a separate model and is not changed by classifier training.

The classifier uses a centered 400-by-400 camera region (scaled proportionally from a 640-by-480 frame), resized to the model's input size. The green square marks the classifier input; yellow boxes show YOLO hand detections. Keep the whole sign inside the green box. YOLO gates classification when it cannot find a hand. A separate `nothing` class lets the classifier reject background frames when it has been trained with webcam samples; results still depend on lighting, framing, and the sample quality.

## Enable the AI chat

Chatbot sends conversation requests through the local Flask server to Anthropic's Claude API. The API key is read from the server's `ANTHROPIC_API_KEY` environment variable and is never sent to the browser or stored in this project. Create an API key in the Anthropic Console, then set it in PowerShell:

```powershell
setx ANTHROPIC_API_KEY "your-anthropic-api-key"
```

Do not commit or share the key. Close and restart Chatbot after setting it; Windows startup shortcuts only receive updated user environment variables after signing out and back in. API usage may incur charges according to your Anthropic account.

## Start automatically

Double-click `start_chatbot.bat` to start the local server, open Chatbot, and automatically start the camera. The first launch installs a **Chatbot Gesture Control** shortcut in your Windows Startup folder, so it also starts when you sign in. The browser may ask for camera permission the first time; allow it for automatic camera start on later launches. To disable sign-in startup, remove that shortcut from your Windows Startup folder.

## Manual start

Use Python 3.13, then run these commands from this folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python sign_server.py
```

Open `http://127.0.0.1:5000` and allow camera access. Keep your whole hand inside the green input box, with fingers unobstructed, palm facing the camera, and a plain background. A sign is typed only when the prediction is confident and consistent across several frames; uncertain predictions are ignored. Each different sign types once; return to neutral before repeating the same sign. The classifier recognizes letters a-c; use the keyboard for spaces and deletion.

The model supports three still-image letter classes (`a`, `b`, and `c`), not full sign-language translation; letters requiring motion may not be reliable. Camera access works on localhost; the browser must be able to reach the local Flask service.

## Train the gesture classifier and no-hand rejection

Start the app and use the sample controls to capture at least 30 webcam samples for each of A, B, C, and **no-hand background**. For no-hand samples, keep your hand out of the green box; vary the background and lighting you expect to use. For letter samples, select the matching letter and hold the pose in the box. Samples are saved locally under `%LOCALAPPDATA%\ChatbotGesture\webcam-dataset`.

Then run the trainer from this folder:

```powershell
.\.venv\Scripts\python.exe train_sign_model.py
```

The trainer uses the `a`, `b`, and `c` folders in `dataset - Gesture Speech` plus the four webcam sample folders, validates on held-out webcam images, and saves:

```text
models\sign_model.keras
models\sign_model.labels.json
```

After training, stop the running `sign_server.py` process and run `start_chatbot.bat` again to load the four-class model; closing only the browser does not reload it. If the current model predates the `nothing` class, the app continues to run and the sample status indicates that no-hand rejection is not yet enabled. Training does not retrain the YOLO hand detector. The notebook `simple-training-test.ipynb` runs the same trainer.
