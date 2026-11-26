# SignSense - Indian Sign Language to Text & Speech

Real-time Indian Sign Language word recognition on INCLUDE-50, with a study of how missing
hand landmarks affect recognition and how well different filters recover them.

## Credits

- **UI design:** teammate's [Devagg546/Sign-speak](https://github.com/Devagg546/Sign-speak)
  (SignSpeakAI). The Streamlit layout, dark card styling, sidebar navigation and in-page
  webcam loop are adapted from its `app.py`. Its ASL model, features and word list were
  replaced by our ISL pipeline.
- **Base project:** [aju22/Real-Time-ISL-Translation](https://github.com/aju22/Real-Time-ISL-Translation)
  (MediaPipe keypoints + LSTM for ISL greetings). SignSense keeps its core idea (MediaPipe
  body/hand landmarks -> recurrent network) and rebuilds the data pipeline, training and
  evaluation on the full INCLUDE-50 subset.
- **Dataset:** INCLUDE (Sridhar et al., ACM MM 2020), https://zenodo.org/record/4010759
- **Pose files:** pre-extracted MediaPipe Holistic keypoints for INCLUDE from the OpenHands project.

## Setup

**Python 3.11** (tested with 3.11.9). mediapipe 0.10.14 only supports Python 3.9-3.12.

```powershell
# Windows
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app\app.py
```

```bash
# macOS
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/streamlit run app/app.py
```

The trained models, metrics, figures and split lists are in the repo, so **the app runs without
the dataset or retraining**. To rerun steps 1-3 you also need the OpenHands INCLUDE pose files
(`Pose_Signs.zip`, `Train_Test_Split.zip`) unzipped into `data/raw/openhands_dl/extracted/`.
See [TESTING.md](TESTING.md) for the live-test protocol.

## Step 1: BiLSTM on INCLUDE-50

Run from this folder:

```powershell
.\.venv\Scripts\python.exe src\build_dataset.py   # splits + normalised arrays
.\.venv\Scripts\python.exe src\train_lstm.py      # train, early stop on validation
.\.venv\Scripts\python.exe src\test_lstm.py       # evaluate ONCE on test
```

Outputs: `data/splits/step1/`, `data/landmarks/step1/`, `results/models/bilstm_step1.pt`,
`results/metrics_step1.json`, `results/figures/step1_*.png`.

## Step 2: HMM baseline

```powershell
.\.venv\Scripts\python.exe src\train_hmm.py       # grid search on validation (PCA x states)
.\.venv\Scripts\python.exe src\test_hmm.py        # evaluate ONCE on test + compare with BiLSTM
.\.venv\Scripts\python.exe src\plot_fan_black.py  # fan vs black trajectories
```

Outputs: `results/models/hmm_step2.pkl`, `results/hmm_val_grid_step2.json`,
`results/metrics_step2.json`, `results/figures/step2_*.png`.

## Step 3: landmark dropout + recovery

```powershell
.\.venv\Scripts\python.exe src\evaluate.py        # ~35 min on CPU (most of it HMM scoring)
```

Simulates whole-hand dropout (random p% of observed frames, or bursts of L frames) on the
test clips and compares zero-fill, hold-last, a constant-velocity Kalman filter, linear
interpolation and an RTS smoother, using the frozen step-1 LSTM and step-2 HMM.
Outputs: `results/metrics_step3.json`, `results/step3_runs.csv`, `results/figures/step3_*.png`.

**Test-set reuse:** step 3 reuses the test set only to evaluate the fixed step-1/step-2 models
under corruption. No model, method or parameter is selected on it. The Kalman/RTS noise
parameters (q, r) were tuned on the validation set (with the same kinds of dropout) and frozen
before the test runs. `evaluate.py` does not touch the step-1/2 marker files, so no `--force`
was needed.

## Step 4: the app

```powershell
cd C:\Users\mazik\Application_AI\signsense
.\.venv\Scripts\streamlit.exe run app\app.py
```

Open http://localhost:8501 in your browser. Pages: **Translator** (live demo), **How It Works**,
**Results**, **Dictionary**, **About**. Direct links work too, e.g. `http://localhost:8501/?page=Results`.

If the in-browser webcam is unreliable, use the OpenCV-window fallback (same engine):

```powershell
.\.venv\Scripts\python.exe app\demo.py            # q = quit, c = clear
```

How the live demo works:
- MediaPipe Holistic runs on the **unmirrored** camera frame (INCLUDE videos are not mirrored).
  The picture is mirrored for display only.
- Features match training exactly: x*width, y*height, z*width pixels, missing hand = NaN.
  The OpenHands x/y swap fix does not apply to live MediaPipe output. Feeding the 192 test clips
  through the live code reproduces step 1 exactly (0.9479).
- Every 3 frames: last 2 s -> normalise -> resample to 30 frames -> linear fill + hold-last at the
  newest frame (no Kalman, per step 3) -> BiLSTM.
- A word is confirmed when the same word has probability >= threshold (default 0.7) for N
  (default 3) predictions in a row, with a 2 s cooldown against repeats. Spoken by pyttsx3 on a
  background thread.
- Live logs are kept **per tester** (name typed on the Translator page) in `results/live/`:
  - `<name>_tests.csv`: recorded test clips, true vs predicted.
  - `<name>_sessions.csv`: FPS and timing of each camera session.
  - `<name>_latency.csv`: each confirmed word, with an approximate sign-end -> word latency
    (sign end = both wrists back at rest after at least 0.3 s of signing).

  The landmarks of recorded clips go to `data/live_tests/<name>/`. Both folders are in
  `.gitignore` (testers share their CSVs directly; see TESTING.md). The Results page combines all
  testers' files found in `results/live/`. Without a name, logs go to `anonymous_*`.
- All numbers on the Results page are read from `results/metrics_step1-3.json` and these CSVs.
- Team, course and institution on the About page are read from `app/about.json`. Fill them in there.

Speed measured on this laptop (CPU only, 640x480 webcam):

| What | Value |
|---|---|
| Camera + MediaPipe loop, **nobody in view** (script) | 19.8 FPS, MediaPipe 44.7 ms/frame (median) |
| Streamlit Translator page in Chrome, **nobody in view** | 14.2 FPS on screen (12.3 FPS session average incl. start-up) |
| OpenCV fallback window, **nobody in view** (headless test) | 18.4 FPS |
| **Real 89 s session with a person signing** (2026-11-27; log since deleted) | **4.0 FPS**, MediaPipe 191.7 ms/frame, model 21.5 ms/prediction |
| One prediction (normalise + resample + fill + BiLSTM, 2 s window, offline) | 16.7 ms median, 22.3 ms p95 |

With a person in view MediaPipe also runs its hand and pose models, which is much slower on this
CPU. At 4 FPS a 2 s window holds only about 8 frames.

`starlette<1` is pinned in requirements.txt: with starlette 1.10, Streamlit 1.60 returned HTTP
500 for every image (figures and webcam frames).

### Screenshots

| Translator | How It Works |
|---|---|
| ![Translator](docs/screenshots/translator.png) | ![How it works](docs/screenshots/how_it_works.png) |

| Results | Dictionary | About |
|---|---|---|
| ![Results](docs/screenshots/results.png) | ![Dictionary](docs/screenshots/dictionary.png) | ![About](docs/screenshots/about.png) |

Known limitation: the split is at clip level. INCLUDE has no signer IDs, so the same signer
may appear in both train and test.
