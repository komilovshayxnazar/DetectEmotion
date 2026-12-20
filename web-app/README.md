# Detect Emotion — web app

Runs in the browser. Images are never sent to a server: the model runs in the browser itself through `onnxruntime-web`.

## Layout

```
web-app/
├── index.html
├── style.css
├── app.js
├── creative.js         <- labels, mood map, timeline, session summary, game
├── serve.py            <- local server (with the headers needed for multi-threaded CPU inference)
├── README.md
└── models/
    ├── face_detection_yunet_2023mar.onnx  <- face detector (YuNet, 232 KB)
    ├── emotion_model.onnx   <- the DetectEmotion V6 model, a link (symlink) to the file in ../models_v6/
    ├── labels.json          <- V6 preprocessing settings (with face_scale and lowres added)
    └── emotiefflib/
        ├── enet_b2_7.onnx   <- alternative model (EmotiEffLib, 31 MB)
        └── labels.json
```

## Running

```bash
cd "web-app"
python3 serve.py 8000
```

Then open http://localhost:8000. The camera needs `localhost` or HTTPS.

`python3 -m http.server` works too, but then the model runs on a single CPU thread (slower when WebGPU is not available).

## Live mode

After "Turn on camera (live)", every frame goes through these steps:

1. YuNet finds the face. The face that best matches the one in the previous frame is chosen (so someone else stepping into the frame does not get mixed into the result), and its box is smoothed.
2. The face is cropped the same way as in training and the model runs.
3. The probabilities are averaged over time (about 0.5 s), and the shown emotion changes only when a new emotion leads by more than 8 percentage points. So the result does not jump from frame to frame.

"Analyze this frame" freezes the current frame and analyzes it on its own.

## Video upload

"Upload video" plays a video file (any format the browser can play: MP4/H.264, WebM, MOV from an iPhone in Safari/Chrome) and runs the same pipeline as the camera on it while it plays: face detection, tracking, smoothing, mood map and timeline. The video is not mirrored and keeps its own controls, so it can be paused, rewound or replayed; a paused frame is analyzed once. When the video ends, the session summary covers the whole video. The file stays in the browser; nothing is uploaded to a server.

Frames are analyzed as fast as the model allows (about 3-4 frames/s on a MacBook); frames in between are skipped, so a very short expression (well under half a second) can be missed. To look at one moment closely, pause the video and press "Analyze this frame".

## YouTube link

Paste a YouTube link (`youtube.com/watch?v=…`, `youtu.be/…`, `/shorts/…`, `/live/…` or just the 11-character ID) and press "Analyze YouTube video":

1. The video opens in a YouTube player on the page (`youtube-nocookie.com`, muted autoplay).
2. The browser asks which tab to share: choose **"This tab"** (Detect Emotion) and press **"Share"**.
3. The capture is cropped to the player with Region Capture, and its frames go through the same live pipeline as the camera (face box drawn over the player, smoothing, mood map, timeline). "Stop YouTube analysis" or the browser's own "Stop sharing" button ends it and shows the summary.

Why not read the video directly: the player is a cross-origin iframe, so the page is not allowed to read its pixels, and downloading the video (for example with `yt-dlp`) would break YouTube's terms of service. Tab capture reads only what is already shown on screen; nothing is downloaded, stored or sent anywhere.

Limits: needs a desktop browser that can share a tab (Chrome or Edge; Region Capture is Chromium-only — elsewhere the whole tab is analyzed and no face box is drawn). The user has to confirm sharing each time. Faces should be reasonably large in the player. The iframe uses the `credentialless` attribute so that it can load in this cross-origin isolated page (see `serve.py`).

## Creative features (`creative.js`)

All of these are derived from the model's 7 probabilities, so they need no extra model. They work for the camera, uploaded videos and YouTube links (the game only for the camera):

- **Honest labels.** When the top emotion is below 40%, the app says "Not sure — maybe X or Y" instead of guessing. A single emotion gets an intensity ("slightly happy" under 55%, "very happy" from 75%).
- **Compound expressions.** When two non-neutral emotions are both strong (the second at least 25% and less than 25 points behind), they are named together, e.g. "happily surprised" or "fearfully angry" (names after Du, Tao & Martinez, *Compound facial expressions of emotion*, PNAS 2014).
- **Mood map.** The probabilities are placed on Russell's valence/arousal circumplex (unpleasant ↔ pleasant, calm ↔ excited); the dot moves live and leaves a short trail. The positions of the 7 emotions on the map are approximate.
- **Emoji above the face** in the live view.
- **Timeline.** The last 30 s of live probabilities as a stacked area chart.
- **Session summary.** When the camera is turned off: time with a face in view, share of each emotion, the longest smile and the number of emotion changes.
- **Game: "Mimic the emotion".** 5 rounds of 6 s; the app asks for an emotion and the player has to make it the model's top emotion (at least 35%) for 0.7 s. Faster = more points (max 500). "Top emotion" is used rather than a high fixed probability so that fear and disgust, the model's weakest classes, stay playable.

All model runs go through one queue, because `onnxruntime-web` does not allow two runs of a session at once (for example a live frame still running when "Analyze this frame" is pressed).

The model runs on the graphics card through WebGPU (Chrome/Edge), otherwise in WebAssembly. With V6 in Chromium on a MacBook this gives about 4 frames/s.
`onnxruntime-web` 1.31.1 is used: version 1.18 cannot start WebGPU in recent Chrome versions, and the model then falls back to the CPU, which is 5-10 times slower.

## Which model is used

- **Default: DetectEmotion V6 (ConvNeXt ensemble)**: an ensemble of 3 ConvNeXt models trained in the notebook (Kaggle Version 6). Test: accuracy 0.847, macro-F1 0.804. On the 36 internet photos in `wild_test/`: 25/36 (69%) in single-image mode and 25-26/36 in live mode (each photo shown for 4 s as a video; one borderline photo flips between runs).

For grayscale models the browser computes the face crop by hand with the same operations as the Python/OpenCV pipeline (BGR2GRAY, warpAffine, INTER_AREA to 48 px, INTER_LINEAR to 112 px, rounding after each step), because canvas resizing uses a different filter and cost 3 photos (22/36). Checked against Python on all 36 photos: same prediction for every photo, probabilities within 0.03; it takes about 1.5 ms per frame.
- **EmotiEffLib `enet_b2_7`** ([sb-ai-lab/EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib), Apache-2.0): from the selector on the page or with `?model=emotiefflib`. Trained on AffectNet; 28/36 (78%) on `wild_test/`. AffectNet is provided for non-commercial research use only.

Each model's `labels.json` sets its preprocessing (`img_size`, `grayscale`, `mean`, `std`, `lowres`, `face_scale`), so a model can be swapped without changing `app.js`.

## How the face crop for V6 was chosen

The model was trained mostly on 48×48 FER2013 images. These are cropped very tightly: about 0.8-0.9 times the YuNet box (which is also why YuNet cannot find a face in most of them). The previous app version cropped 1.3 times the box, so the model saw the face much smaller than in training. On the 36 photos in `wild_test/`:

| face_scale | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 1.3 (old) | 1.5 |
|---|---|---|---|---|---|---|---|
| accuracy | 0.69 | 0.69 | 0.64 | 0.69 | 0.61 | 0.47 | 0.47 |

0.9 was chosen: it scores the same as 0.8, but does not cut off part of the face when the box shifts a little. Shrinking the crop to 48 px (`lowres: 48`) also matters: without it, accuracy at a 0.8 crop drops to 0.25.

## Notes

- **Face detection:** YuNet (OpenCV Zoo, MIT license, author Shiqi Yu) runs in the browser through `onnxruntime-web`. If an image has several faces, the largest one is analyzed (in live mode, the tracked face). If YuNet fails to load, the browser's `FaceDetector` API is used (if available).
- **No face, no result.** The emotion model only ever sees a detected face. A photo, frame or video part without a face gets no emotion at all ("No face found … nothing to analyze"); in live mode the result disappears 0.5 s after the face leaves, and such time is not counted in the timeline or the summary. A detection also has to pass a landmark check (eyes above the nose, nose above the mouth, eyes apart, all five points inside the box) and be at least 24 px, which removes face-like patterns. Checked on a black frame, a cartoon (Big Buck Bunny), clouds and screenshots of web pages (no result for any) and on the 36 `wild_test/` photos (all 36 faces still found).
- **Model output:** logits (EmotiEffLib) or log-probabilities (V6); `app.js` turns both into probabilities with softmax.
- **Lighting and angle:** the model was trained mostly on frontal faces. In live mode the result is much more reliable when the face is well lit and looks straight at the camera.
