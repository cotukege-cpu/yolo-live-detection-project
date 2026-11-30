# Real-Time Object Detection with a Custom-Trained YOLO Model

Point your laptop webcam at your desk and this program draws a box around
what it sees, tells you what each thing is, and shows how fast it is running.
Everything happens on your own computer. 
**No video is saved, uploaded, or sent anywhere.**

It uses two models at the same time:

- **Green boxes:** a ready-made YOLO11 model that already knows everyday
  objects like people, cups, phones, keyboards and chairs.
- **Orange boxes:** a small model I trained myself on photos I took of my
  own things:
  game controller, keys, wallet, deodorant spray, watch and toy figure.

On the screen you also get a live FPS counter and a count of every object
type currently in view.


## Try it yourself 

(Windows)

You need Python 3.10 or newer (I tested it on 3.14). When installing Python,
tick "Add python.exe to PATH". Then open Command Prompt in the project folder:

    py -m venv .venv
    .venv\Scripts\activate.bat
    pip install -r requirements.txt
    yolo settings sync=False
    python detect.py



Notes:

- The first run needs internet once, to download the ready-made model.After that it works offline.
- "yolo settings sync=False" turns off the anonymous usage statistics of the
  Ultralytics library.
- If the camera does not open, check Windows Settings > Privacy & security >
  Camera, and close apps that use the camera (Teams, Zoom, ...).
- Press *q* or *ESC*, close the window, or press *Ctrl+C* to quit. The
  camera is always released properly when the program exits.



## Privacy 

The program only displays frames on the screen. There is no code that
records video, saves images, or sends data over the network while it runs.
The photos I used for training are not part of this repository.

## How I built the custom model

The ready-made model recognises 80 common object types, but not my wallet or
my keys. So I trained my own:

1. `collect.py` takes photos from the webcam (a photo is saved only when you
   press SPACE).
2. `label.py` is a small labeling tool I wrote with OpenCV: you drag a box
   around the object in each photo.
3. `prepare_dataset.py` splits the labeled photos into a training set and a
   validation set (the newest 20% of each object's photos are kept for
   validation).
4. I fine-tuned YOLO11n on a laptop CPU for 50 epochs, using about 250 photos
   in total.
5. `detect.py` runs the ready-made model and my model on every camera frame.

## Results

Score on the validation photos (mAP50: 1.0 is perfect, 0 is useless):

| Object | mAP50 |
|---|---|
| All objects | 0.946 |
| deodorant_spray | 0.926 |
| game_controller | 0.896 |
| keys | 0.967 |
| toy_figure | 1.000 |
| wallet | 0.987 |
| watch | 0.903 |

Speed: about 14 FPS on an Intel Core i7-1165G7 laptop CPU  with both models running.

## limitations

- **Small dataset.** Some objects have fewer than 20 training photos, and all
  photos were taken in the same room. The validation photos look similar to
  the training photos, so the scores above are probably too optimistic.
  
- **Surrounding Difference** In a quick test in daylight the objects were still found but still
  strong direct light and unusual backgrounds make it less reliable.
  
- **False alarms.** My model never saw photos without any of its objects.
  With a low confidence setting it once labeled my face as a watch. Raising
  `CUSTOM_CONF` to 0.60 in `detect.py` fixed that in my tests. The proper fix
  would be adding "nothing here" photos and retraining.
  
- Python 3.14 makes PyTorch print a harmless FutureWarning.

## Tweak it

The settings are at the top of `detect.py`: confidence thresholds
(`COCO_CONF`, `CUSTOM_CONF`), image sizes (smaller is faster, bigger is more
accurate), and which everyday objects to show (`COCO_WANTED`).


## Files

| File | What it does |
|---|---|
| `detect.py` | The live detection app |
| `custom_v1.pt` | My trained model |
| `collect.py` | Captures training photos from the webcam |
| `label.py` | Local tool to draw boxes on photos |
| `prepare_dataset.py` | Builds the training folder |
| `classes.txt` | The list of my custom objects |

## Built with

Python, OpenCV, PyTorch and Ultralytics YOLO11.
