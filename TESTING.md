# Testing SignSense live

Goal: measure how well the model recognises **a new signer** (you). The model was trained on the
INCLUDE dataset, so your clips are an honest "real world" test. Please follow the steps exactly
so everyone's results can be combined.

## 1. Setup (once)

You need **Python 3.11** (3.9-3.12 works; mediapipe does not support 3.13 yet) and a webcam.

### Windows (PowerShell)

```powershell
cd path\to\signsense
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No Python 3.11? Install it from https://www.python.org/downloads/ (tick "Add to PATH").

### macOS (Terminal)

```bash
cd path/to/signsense
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

No Python 3.11? `brew install python@3.11`. The first time the app opens the camera, macOS asks
for camera permission for your Terminal (or VS Code). Allow it, then restart the app.

## 2. Run the app

| | Windows | macOS |
|---|---|---|
| Streamlit app (main) | `.\.venv\Scripts\streamlit.exe run app\app.py` | `.venv/bin/streamlit run app/app.py` |
| OpenCV fallback window | `.\.venv\Scripts\python.exe app\demo.py` | `.venv/bin/python app/demo.py` |

The Streamlit app opens at http://localhost:8501. Use the fallback window only if the webcam does
not work in the browser page. In the fallback window press **q** to quit and **c** to clear.
Recording test clips only works in the Streamlit app.

If the wrong camera opens, change **Camera index** under *Advanced* (Streamlit), or run
`app/demo.py --camera 1`.

## 3. Right-hand check (30 seconds, do this first)

1. Go to **Translator** and press **Start camera**.
2. Keep both hands down, then raise **only your right hand** in front of your chest.
3. The status card must say **Right hand: seen** and **Left hand: missing**.
4. Then raise only your left hand: it must say **Left hand: seen**.

The picture on screen is mirrored like a selfie, but "right" always means *your* right hand. If
the labels are swapped, stop and tell the team: the results would not be valid.

## 4. Sitting and lighting

- Sit about **1-1.5 m** from the camera. Your **head to waist** and both hands must be in view,
  including your hands when resting at your waist. The training videos were framed this way.
- Face the camera, sitting upright and centred.
- Use even, front light (a window or lamp in front of you, not behind you).
- A plain background helps. Avoid other people in view.
- Wear sleeves that contrast with your skin and the background if possible.
- Before each sign, rest your hands at your waist. After the sign, return them to rest.

## 5. Record test clips

1. On the Translator page, type your **Tester name** (use the same name every time, e.g.
   `Kriti`). Your results go to your own log file.
2. Choose **10-15 different words** from the **Dictionary** page. Mix some "works well" words
   with a few "often confused" ones, and write your list down before you start.
3. For each word, record **2-3 clips**:
   - Pick the word under *Word you will sign*, leave *Clip length* at 2.5 s (use 3-3.5 s for
     long signs), press **Record**.
   - Wait for the 3-second countdown on the video, then sign the word **once**, starting and
     ending with your hands at rest.
   - The result (signed vs predicted) appears under the video. **Do not re-record a clip
     because it was wrong**; every attempt counts. Only re-record if something clearly broke the
     clip (someone walked in, you started late). If you do, write that down.
4. That is 20-45 clips in total, about 15 minutes.

If you do not know how to sign a word, watch the INCLUDE reference videos
(https://zenodo.org/record/4010759) or ask the team. Do not guess.

## 6. Where your results are saved

| What | File |
|---|---|
| Your test clips: signed vs predicted, confidence, frames | `results/live/<your name>_tests.csv` |
| Camera sessions: FPS and timing | `results/live/<your name>_sessions.csv` |
| Words confirmed in free signing, with latency | `results/live/<your name>_latency.csv` |
| Landmarks of each recorded clip (no video, not committed) | `data/live_tests/<your name>/` |

The **Results** page shows all testers' clips found in `results/live/`. These logs are listed in
`.gitignore`, so they are **not** pushed with the code: after testing, send your three
`results/live/<your name>_*.csv` files to the team (e.g. by chat or a shared drive). To see
everyone's results in the app, put all testers' files into `results/live/` on one computer.

## 7. Please also note (in a message to the team)

- Your laptop/OS and webcam, and the FPS shown in the status card.
- Lighting and background (e.g. "daylight, plain wall").
- Whether you are left- or right-handed, and whether you have signed ISL before.
- Anything odd (crashes, the camera not opening, speech not working).
