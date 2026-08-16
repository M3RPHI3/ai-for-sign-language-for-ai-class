# ASLO Phase 2

Real-time Sign → Text web prototype for ASLO.

## Phase 2 goals

- Browser webcam capture with `getUserMedia`
- Send frames to Flask inference API
- MediaPipe Hands + Pose feature extraction
- 162-dimensional landmark feature vector
- Confidence threshold (`0.70`)
- 10-frame prediction smoothing
- START / STOP / NEUTRAL / IDLE treated as control states
- Sentence builder with 1.2 s cooldown
- Undo (`Z`) and Clear (`C`)

## Project structure

```text
ASLO-Phase2/
├── app.py
├── inference.py
├── requirements.txt
├── models/
│   └── model.pt       # add your trained TorchScript model here
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/app.js
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` and allow camera access.

## Model

The server expects a TorchScript model at:

```text
models/model.pt
```

Input shape should be `(batch, 162)` for the current MLP pipeline. Replace `self.labels` in `inference.py` with the labels used by your trained model.

If no model is present, the web pipeline still runs and returns `IDLE` so camera/API integration can be tested independently.

## Next step

Phase 2.1 should connect the existing trained ASLO model and preserve the exact training-time landmark ordering + normalization.
