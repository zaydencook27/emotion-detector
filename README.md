# Emotion detector

Point your webcam at yourself (or a few friends) and a desktop window draws a box around every face with its emotion, a confidence score, and a bar chart of all 7 emotions: happy, sad, angry, surprised, fear, disgust, neutral.

There are two ways to use it: the **desktop app** (`python app.py`, or double-click `Emotion Detector.bat` on Windows) puts everything below in one window with tabs, and the **command-line app** (`python emotion_cam.py`) opens one camera window with keyboard shortcuts. Both work straight away with a pretrained model. On top of the live detection you can:

- **Stick a cartoon emoji on each face** instead of only a box (`--emoji`, key `e`).
- **Log your moods**: a live 30-second timeline in the window, and when you stop, a CSV file plus a self-contained HTML report with an emotion timeline and per-face summary (`--log`, key `l`).
- **Play "hold that face"**: the app names an emotion, you make that face and hold it for one second to score. Your best score is saved (`--game`, key `g`).
- **Train your own model** on FER-2013 with two model shapes (a small CNN or a ResNet), resume training, stop early, then **compare it head to head with the pretrained FER+ model**.

## Files

| File | What it does |
|---|---|
| `emotion_cam.py` | The app: opens the webcam, finds faces, draws labels, emoji, bars, the timeline and the game. Start here. |
| `emotion_model.py` | Loads an emotion model (pretrained or yours) and turns a face crop into 7 probabilities. |
| `face_tracker.py` | Follows each face across frames and smooths its probabilities so labels don't flicker. |
| `emoji_draw.py` | Colours, text faces, and the cartoon emoji drawn with OpenCV shapes. |
| `mood_log.py` | Records mood samples, draws the live timeline, and writes the CSV + HTML session report. |
| `game.py` | The "hold that face" game: rules, scoring, saved best score, and the game panel. |
| `train_fer2013.py` | Trains your own model on FER-2013 with PyTorch and exports it for the app. |
| `compare_models.py` | Scores your model and FER+ on the same FER-2013 test faces and prints a table. |
| `fer2013_data.py` | Shared FER-2013 loader (folder layout or `fer2013.csv`). |
| `app.py` | The desktop app window (Tkinter, dark theme): Home, Live, Files, Mood log, Game, Train, Compare and Settings tabs. Start it with `python app.py`. |
| `app_live.py`, `app_files.py`, `app_mood.py`, `app_game.py`, `app_train.py`, `app_settings.py` | One module per tab (Train and Compare share `app_train.py`). They build the pages and drive the worker. |
| `app_session.py` | The background worker behind the Live tab and the Files video player: loads the model, reads frames, draws, records mood logs, plays the game and saves screenshots. It has no Tkinter in it, so it is easy to test. |
| `app_theme.py`, `app_store.py`, `app_tasks.py` | Dark colours, fonts and widgets (`app_theme.py`); the `saves/` folder, settings file, image reading and saved sessions (`app_store.py`); background training, compare and photo jobs plus the form checks (`app_tasks.py`). |
| `Emotion Detector.bat` | Windows launcher: double-click it to set up and open the desktop app. |
| `tests/` | Unit tests for the tracker, drawing, mood log, game, training, comparison, the command-line app and the desktop app. |
| `requirements.txt` | What the app needs. `requirements-train.txt` adds what training and comparing need. |
| `.vscode/` | Run configurations, setup tasks and settings for VS Code (see below). |

## Setup

You need Python 3.10 or newer.

```bash
cd emotion-detector
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Desktop app (window)

`app.py` is a dark desktop window that brings everything in this project together. It uses Tkinter (built into Python on Windows and macOS) and needs the packages in `requirements.txt`.

**Windows: the easy way.** Double-click **`Emotion Detector.bat`** in the `emotion-detector` folder. The first time, it creates a private Python environment in `.venv`, installs the packages and opens the app. That first run takes a minute or two and needs internet. After that, double-clicking the file opens the app right away. If something goes wrong, the black window stays open and tells you why.

**Any system, from a terminal:**

```bash
cd emotion-detector
python -m venv .venv
.venv\Scripts\activate             # Windows;   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

On Linux, Tkinter is sometimes missing from Python. Install it once with `sudo apt install python3-tk` (Debian/Ubuntu) or `sudo dnf install python3-tkinter` (Fedora).

The tabs run across the top of the window:

| Tab | What you can do there |
|---|---|
| Home | The starting page. Press **Start camera** to open the live view with the current camera and model (use **Change** or **Settings** to pick another camera), or open a photo or a video. It also shows the camera, detector and model in use, how many sessions you have saved, your best game score, and an **Open saves folder** button. |
| Live | The webcam with every option from the command-line app: **Start camera**, **Screenshot**, **Start recording** / **Stop and save** (writes the CSV and the HTML report), **Open report**, checkboxes for the emoji, bar charts, mood timeline and mirror, a **Smoothing** slider, and the hold-that-face game (**Start game** / **Stop game**). The camera runs in a background thread, so the buttons and sliders react at once. |
| Files | **Open photo...**: the photo is processed, saved to `saves/photo_<name>_<date>_<time>.png` and shown with its labels, emoji and bars; tick or untick emoji and bars to draw it again. **Open video...**: Play video, Pause / Resume, Stop, Screenshot, Open report, and tick **Save a mood log for this video** to get the CSV and HTML report. Videos play at their own speed. |
| Mood log | Every saved session in `saves/`, newest first. Select one to see its dominant emotion, faces, recorded time, emotion bars and a line per face, and open the HTML report or the CSV. **Start a recording** jumps to the Live tab and starts a camera session with the log on. |
| Game | Your best score and a **Play now** button that jumps to the Live tab and opens the camera in game mode. |
| Train | Train a model on FER-2013 without typing commands: pick the data folder (or CSV), the model type, epochs, batch size and so on, press **Start training** and watch the log. **Stop** cancels the run. When it finishes, **Use this model** makes the app use your new model (and offers it on the Compare tab). If PyTorch, onnx or Pillow are missing, a button installs them. |
| Compare | Compare your model with FER+ on the same test faces, watch the log and press **Open comparison** for the Markdown table. |
| Settings | Camera number, face detector (YuNet or Haar), smallest face size, model file (empty = pretrained FER+, **Use pretrained FER+** clears it), and the `saves/` location. **Save settings** applies them; **Reset to defaults** puts everything back. |

**One place for your files: `saves/`.** Everything the desktop app writes lands in the `saves/` folder inside the project:

| File in `saves/` | What it is |
|---|---|
| `mood_<date>-<time>.csv` and `.html` | Mood logs and their reports |
| `emotion_<date>_<time>.png` | Screenshots from the Live tab |
| `photo_<name>_<date>_<time>.png` | Processed photos from the Files tab |
| `game_scores.json` | Your best game score |
| `settings.json` | Your settings (saved by itself whenever you change something) |
| `comparison.md` | The last Compare table, if you save it there |
| `error.log` | Only written if something went wrong inside the window |

The **Open saves folder** button on the Home tab opens it in File Explorer (or Finder on macOS). `saves/` is in `.gitignore`, so your recordings are not uploaded with the code.

Good to know:

- The desktop app and the command-line app use the same engine and the same models (`models/`), so a model you train works in both. The command-line app is unchanged and still works on its own.
- The emoji, bar chart and timeline checkboxes are shared by the Live and Files tabs: changing one in either tab changes it in both and saves it in `settings.json`.
- After you change the camera, detector, face size or model in Settings, stop and start the camera on the Live tab to load it.
- The first time a camera or a video starts, the FER+ model is downloaded into `models/` (about 34 MB) if it is not there yet. After that it works offline.
- The Train and Compare tabs run `train_fer2013.py` and `compare_models.py` as a separate process, exactly like the commands further down. You can keep using the other tabs while they run.
- Closing the window stops the camera and any running training; it asks first if a training or comparison job is still running.

## Run the command-line app

```bash
python emotion_cam.py
```

The first run downloads two small models into `models/`: the FER+ emotion model (about 34 MB) and the YuNet face detector (about 230 KB). After that it works offline.

On macOS the first run may fail to open the camera until you allow it: System Settings > Privacy & Security > Camera, then turn on your terminal app (or VS Code) and run it again.

**Keys in the window:**

| Key | What it does |
|---|---|
| `q` or `Esc` | Quit |
| `h` | Show or hide the key list on screen |
| `s` | Save a screenshot (`emotion_YYYYMMDD_HHMMSS.png`) |
| `b` | Show or hide the bar charts |
| `e` | Show or hide the cartoon emoji on each face |
| `t` | Show or hide the mood timeline |
| `l` | Start or stop the mood log (saves the CSV and report when it stops) |
| `g` | Start or stop the "hold that face" game |
| `m` | Mirror on or off |
| `+` / `-` | More or less smoothing (0 = jumpy, 0.95 = very steady) |

**Other ways to run it:**

```bash
python emotion_cam.py --emoji                          # start with emoji on each face
python emotion_cam.py --log logs/mood.csv              # record moods + timeline, save the report at the end
python emotion_cam.py --log logs                      # same, but pick a timestamped file name inside logs/
python emotion_cam.py --game --emoji                   # start in the hold-that-face game
python emotion_cam.py --image group_photo.jpg          # a photo (prints the top 3 emotions per face)
python emotion_cam.py --image photo.jpg --out result.png --emoji
python emotion_cam.py --video clip.mp4                 # a video file
python emotion_cam.py --video clip.mp4 --log logs/clip.csv --emoji
python emotion_cam.py --camera 1                       # a second webcam
python emotion_cam.py --smoothing 0.85                 # steadier labels
python emotion_cam.py --detector haar                  # OpenCV's older built-in face detector
python emotion_cam.py --model my_emotion_model.onnx    # your own trained model
```

## Emoji faces

With `--emoji` (or key `e`) the app draws a round cartoon face on the top-right corner of every face box: closed smiling eyes for happy, raised inner brows for sad, a tongue out for disgust, and so on. Each one is drawn with OpenCV shapes, so there are no image files to download and they stay sharp at any size. The emoji uses the same colour as the face box and the bar chart.

## Mood log and session report

Start a log with `--log FILE.csv` (or press `l` at any time; the app then writes to `logs/mood_<date>-<time>.csv`). While the log runs:

- Every visible face is sampled 4 times a second and the current emotion is remembered.
- A strip at the bottom of the window shows the last 30 seconds for the largest face in view. Press `t` to hide or show it.
- The bottom line shows `REC` while recording.

Press `l` again, or quit the app, to save two files next to each other:

- **`mood.csv`** has one row per sample: `time_s, track_id, emotion, confidence`, then the probability of each of the 7 emotions. You can open it in Excel, Google Sheets or pandas.
- **`mood.html`** is a single self-contained report you can open in any browser (no internet needed): the dominant emotion, faces seen, recorded time, an emotion timeline with one lane per face, how much time went to each emotion, and a summary card for every face (time seen, mean confidence, emotion shares).

Faces are numbered in the order they appear (`Face 1`, `Face 2`, ...). If a face leaves the picture for more than 8 frames and comes back, it gets a new number; keep one person in view for a clean single-face report. A session with no faces writes no files.

## Hold-that-face game

Start it with `--game` or press `g`. Rules:

- A round shows a target emotion (for example **"Make a happy face!"**) with a 15-second timer.
- Make that face and hold it for 1 second. The hold bar fills while your top emotion matches the target and drains quickly when it does not.
- The faster you match, the more you score: **100 points minus 5 for each whole second used**, and never less than 10. A streak counts how many rounds in a row you won.
- If the timer runs out, the round is lost and your streak resets. A new target appears after each round.
- If several faces are in view, the largest face (nearest to the camera) is the player. The round timer waits while no face is visible.
- Your best score is saved to `game_scores.json` (change it with `--scores FILE`), so it is still there next time. Press `g` again or quit to end the game; you can also play `--game` on a video file to try it without a webcam.

Tips: keep your face in view and the lighting even, use `+`/`-` to change smoothing (more smoothing = steadier labels), and remember the labels come from the model: a big obvious expression works best. The game commands are also printed in the terminal (`+N points! Score ...`).

## Run it in VS Code

The `.vscode/` folder makes this a ready-to-go VS Code project.

1. **File > Open Folder...** and pick the `emotion-detector` folder (the folder itself, not its parent, or VS Code won't see `.vscode/`). Install the recommended Python extension when it asks.
2. **Terminal > Run Task... > Set up .venv.** This creates `.venv` and installs `requirements.txt`. For training, also run **Install training extras**. To check everything works, run **Run tests**.
3. If VS Code doesn't pick up the new environment by itself: **Cmd/Ctrl+Shift+P > Python: Select Interpreter** and choose `.venv`.
4. Open the **Run and Debug** view (Cmd/Ctrl+Shift+D), pick a configuration from the dropdown and press **F5**:

| Configuration | What it runs |
|---|---|
| Desktop app (window) | `app.py`: the whole desktop app with tabs |
| Webcam | `emotion_cam.py` on camera 0 |
| Webcam (second camera) | `--camera 1` |
| Webcam + emoji + mood log | `--emoji --log logs/mood.csv` |
| Webcam + hold-that-face game | `--game --emoji` |
| Webcam with my trained model | `--model` and `--emoji`, asks for the `.onnx` path |
| Image file | `--image` and `--out emotion_result.png` (plus `--emoji`) |
| Image open in editor | `--image` on whichever image you have open in VS Code |
| Video file | `--video`, asks for the path |
| Train on FER-2013 | `train_fer2013.py`, asks for the data path, epochs and `cnn` or `resnet` |
| Compare my model with FER+ | `compare_models.py`, asks for the data path and your model; saves `comparison.md` |

Because these run under the debugger, breakpoints work: try one inside `EmotionModel.predict`, `FaceTracker.update` or `HoldThatFaceGame.update` to watch what happens. Press `q` in the command-line camera window (not the VS Code terminal) to quit, close the desktop window, or press Shift+F5 to stop.

**macOS camera permission:** the camera is requested by VS Code, not by Python. The first time, macOS should ask; if it doesn't (or you clicked Don't Allow), go to System Settings > Privacy & Security > Camera, turn on Visual Studio Code, then quit and reopen VS Code.

## Train your own model

1. Download FER-2013 from Kaggle: <https://www.kaggle.com/datasets/msambare/fer2013>. Unzip it so you have `fer2013/train/<emotion>/` and `fer2013/test/<emotion>/`. (The original `fer2013.csv` works too.)
2. Install the training extras: `pip install -r requirements-train.txt`
3. Train: `python train_fer2013.py --data fer2013`
4. Run the app with it: `python emotion_cam.py --model my_emotion_model.onnx`

The desktop app's **Train** tab does steps 2 to 4 for you: pick the data folder, press **Start training**, then **Use this model** when it finishes.

Training writes three files: `my_emotion_model.onnx` (the model), `my_emotion_model.json` (its label list and input size, which the app needs beside the `.onnx`) and `my_emotion_model.pt` (the best weights plus a little training state).

**Choices you can make:**

| Flag | Default | What it does |
|---|---|---|
| `--arch cnn` or `--arch resnet` | `cnn` | `cnn` is a small VGG-style net (about 6 million weights, fast). `resnet` adds shortcut connections and an average pool (about 11 million weights, usually a bit more accurate, slower). |
| `--resume FILE.pt` | off | Continue from a checkpoint saved by an earlier run. It keeps the old model type, starts from the saved best weights and only saves again if the new run beats its best score. |
| `--early-stop N` | `0` (off) | Stop when N epochs in a row bring no better test accuracy. Saves time on long runs. |
| `--history FILE.csv` | off | Write one row per epoch: loss, test accuracy and seconds taken. Handy for making a chart. |
| `--seed N` | `42` | Random seed, so a run can be repeated. |

Examples:

```bash
python train_fer2013.py --data fer2013 --epochs 2 --batch 8   # quick smoke test
python train_fer2013.py --data fer2013 --arch resnet --early-stop 8 --history run.csv
python train_fer2013.py --data fer2013 --resume my_emotion_model.pt --epochs 10
python train_fer2013.py --data fer2013.csv --arch resnet --epochs 40
```

**Speed.** The default 40 epochs of the CNN take roughly 15 to 30 minutes on a GPU, and several hours on a laptop CPU. The ResNet is slower. Apple Silicon Macs use the GPU (`mps`) automatically. Do a quick check first with `--epochs 2`.

**On Google Colab (free GPU):** Runtime > Change runtime type > T4 GPU, upload `train_fer2013.py`, `fer2013_data.py` and the dataset zip, then run:

```
!unzip -q archive.zip -d fer2013
!pip install -q onnx pillow
!python train_fer2013.py --data fer2013
```

Download `my_emotion_model.onnx` and `my_emotion_model.json` and put them next to `emotion_cam.py`.

**What accuracy to expect.** Around 65 to 70% test accuracy is a good result on FER-2013. That sounds low, but people only agree with FER-2013's labels about 65% of the time, because the photos are tiny, blurry and often ambiguous. "Disgust" has very few examples, so every model is weakest there. The pretrained FER+ model was trained on the same faces relabeled by 10 people each, so it will usually feel a little better than yours. Beating it is a fun challenge.

**Finish an existing model?** If you only have an `.onnx` + `.json`, you cannot resume it (training needs the `.pt` file). Run training again or start from an earlier `.pt`.

## Compare your model with FER+

`compare_models.py` scores the pretrained FER+ model and your model on the same FER-2013 test faces and prints an overall table (accuracy and macro F1) plus how often each emotion is recognised (recall). It needs `requirements.txt` and `pillow` from `requirements-train.txt`; PyTorch is not needed.

The desktop app's **Compare** tab runs the same script for you.

```bash
python compare_models.py --data fer2013 --model my_emotion_model.onnx
python compare_models.py --data fer2013 --model my_emotion_model.onnx --limit 500   # quick check
python compare_models.py --data fer2013 --model my_emotion_model.onnx --out comparison.md
```

Macro F1 averages the F1 score across the emotions, so the rare ones count as much as the common ones; it is a fairer single number than accuracy. Recall for an emotion is the share of test faces with that emotion that the model got right. Expect your model to be weaker on "disgust" and "fear" no matter what; FER-2013 has very few of them. Compare on the full test set (`--limit 0`, the default) for numbers you can trust. With `--limit`, the first N test faces are used (the folder layout groups them by emotion, so a small limit can be misleading).

## Tests

The project has a unit test suite that needs no webcam, no downloads and no dataset:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

It checks the face tracker, label/bar/emoji drawing (including that the bar chart always stays inside the frame), the mood log and HTML report, the game rules and score file, the FER-2013 loaders, ONNX export compatibility, the command-line app's key handling on a small generated video, and the desktop app: `saves/` paths and settings, the form checks, the background jobs, the Live/Files worker (with a fake camera, model and detector) and the window itself (`tests/test_app_window.py`).

Tests that need PyTorch are skipped automatically when `requirements-train.txt` is not installed. The window tests need Tkinter and a display and are skipped on a machine without them (or run with `xvfb-run` on a server). To run everything, install `requirements-train.txt` first.

## How it works

Every frame from the webcam goes through four steps.

**1. Find the faces.** `YuNetDetector` runs YuNet, a tiny neural network built into OpenCV, over the whole frame and returns a box for every face. It copes with tilted heads and poor lighting. If it can't be downloaded, the app falls back to `HaarDetector`, the classic face detector that ships inside OpenCV. That one is older and pickier: it wants faces looking roughly straight at the camera. `crop_face` cuts each face out of a grayscale copy of the frame with a 10% margin; a box that lies outside the frame is skipped safely.

**2. Guess the emotion of each face.** `EmotionModel.predict` resizes the crop to the model's input size (64×64 for FER+, 48×48 for yours), runs it through the network with ONNX Runtime, and turns the raw scores into probabilities with softmax. FER+ also predicts an 8th emotion, "contempt", which is dropped, and the other 7 are rescaled to add up to 100%.

Both models are ONNX files that take raw 0 to 255 pixels, which is why one small class can run either. Your trained model does its own pixel scaling inside the network (see `EmotionCNN.forward` and `ResNetEmotion.forward`), so the app needs no special code for it. A `.json` file next to it lists its labels in order, so the app knows which output is which emotion. The export uses the classic TorchScript ONNX exporter on every PyTorch version: it passes `dynamo=False` only when that argument exists (PyTorch 2.4 and newer), so PyTorch 2.2 and 2.3 work too.

**3. Smooth it over time.** Each frame is judged on its own, so a raw label would flicker between "neutral" and "sad" many times a second. `FaceTracker` fixes this. It matches each new box to the box from the last frame that overlaps it most (the overlap is measured with IoU, intersection over union). Then it blends the new probabilities into that face's running average:

```
smoothed = 0.7 * smoothed + 0.3 * new
```

So a label only changes when the expression holds for several frames. The box position is smoothed the same way so it doesn't jitter. A face that vanishes for a moment (a blink, a hand in front) keeps its history for 8 frames before it's forgotten. This also gives each face its own identity, which is what makes multiple faces, logs and the game work.

**4. Draw and react.** `annotate` draws a box in the emotion's colour, a label like `:D happy 87%`, the bar chart (placed beside the face, or above its label, or wherever it fits fully inside the frame), and optionally the emoji badge (`emoji_draw.py`). The bar chart and the label shrink or move so they never get cut off at the edge of the frame. The bottom line shows the model in use, the number of faces, the frame rate, the smoothing level and `REC` while logging.

The key loop in `run_stream` then feeds the tracked faces to `MoodLog` (which samples every 0.25 s and draws the timeline strip) and to `HoldThatFaceGame` (which updates the round, hold meter and score, and draws its panel at the top). When logging stops or the video ends, the mood log writes the CSV and builds the HTML report with an inline SVG timeline: samples are grouped into at most 600 columns, so even a long session makes a small file.

**The training script** builds a small VGG-style CNN (`--arch cnn`) or a compact ResNet (`--arch resnet`). While it trains, every face is randomly flipped, rotated, zoomed, shifted and brightened, so the model can't memorise the exact photos and copes with real webcam crops. The rare emotions get more weight in the loss so the model doesn't just ignore "disgust". After each epoch it measures test accuracy (averaging the face and its mirror image), keeps the best weights, and exports them to ONNX at the end. `--resume` loads a saved `.pt`, `--early-stop` stops when accuracy stalls, and `--history` writes a CSV per epoch. `compare_models.py` reuses the same FER-2013 loader (`fer2013_data.py`) to score both models on the test split.

## Troubleshooting

- **"Couldn't open video source 0":** another app (Zoom, Teams, a browser tab) may be holding the camera. Close it, or try `--camera 1`.
- **No faces found:** face the light, move closer, or lower `--min-face` (default 60 pixels).
- **"Couldn't open a window to show the image":** your OpenCV build has no window support (a headless install or a server). Use `--out result.png` with `--image` to save the picture instead.
- **Model download fails:** the error lists the URLs. Download the file by hand and put it in `models/` with the name shown.
- **"Can't find model file" / "Can't find ...json":** `--model` needs both `your_model.onnx` and `your_model.json` beside each other.
- **No mood log was written:** a session with no detected faces saves nothing; check that the app sees a face (`faces: 1` in the bottom line). A failed log write prints the reason instead of crashing.
- **A weird game score:** delete `game_scores.json` (in `saves/` for the desktop app; or use `--scores`) to start again; a damaged score file simply counts as zero.
- **`AttributeError: CascadeClassifier`:** you have OpenCV 5, which removed the Haar detector. Run `pip install "opencv-python<5"`.
- **The game feels too hard:** try more smoothing (`+`), a brighter room, bigger or more obvious expressions, and face the camera straight on. Keep the target face steady for a full second.
- **Desktop app: `No module named tkinter`:** Tkinter is missing. On Linux run `sudo apt install python3-tk` (Debian/Ubuntu) or `sudo dnf install python3-tkinter` (Fedora). On Windows and macOS, reinstall Python from python.org and keep the "tcl/tk and IDLE" option ticked.
- **Desktop app: `No module named PIL` (or `cv2`, `onnxruntime`):** the packages are missing. Run `pip install -r requirements.txt` with the same Python that starts the app, or close the app and run `Emotion Detector.bat` again.
- **`Emotion Detector.bat` says "Python was not found":** install Python 3.10 or newer from python.org and tick "Add python.exe to PATH" in the installer, then run the file again.
- **The desktop app does not use my new model:** pick it in Settings (or press **Use this model** on the Train tab), then stop and start the camera. Your model needs its `.json` file in the same folder as the `.onnx`.
- **Train or Compare tab says packages are missing:** press **Install training packages** in the yellow banner, or run `pip install -r requirements-train.txt` in the project folder.
- **Where are my files?** Everything the desktop app saves goes in `saves/` inside the project folder. Use **Open saves folder** on the Home tab (or the Mood log tab) to find it.
- **Live tab: "Could not open camera 0":** close other apps that use the camera, or pick another camera number in Settings and start the camera again.

## Ideas to try next

- Save the annotated video to a file (`--out video.mp4` with `--video` or a webcam).
- Show the mood report in a small local web dashboard that updates live.
- Add a Grad-CAM heatmap that shows which part of the face pushed the model towards its answer.
- Fine-tune FER+ on your own webcam photos to make it fit your face and lighting better.
