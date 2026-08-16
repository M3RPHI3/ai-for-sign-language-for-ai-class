import base64
import io
from collections import deque, Counter

import numpy as np
from PIL import Image

try:
    import cv2
    import mediapipe as mp
except Exception:
    cv2 = None
    mp = None

try:
    import torch
except Exception:
    torch = None

CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_FRAMES = 10
ARM_IDX = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

class SignRecognizer:
    def __init__(self, model_path='models/model.pt'):
        self.model = None
        self.model_loaded = False
        self.labels = ['START', 'STOP', 'NEUTRAL', 'IDLE']
        self.history = deque(maxlen=SMOOTHING_FRAMES)

        self.hands = None
        self.pose = None
        if mp is not None:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        if torch is not None:
            try:
                self.model = torch.jit.load(model_path, map_location='cpu')
                self.model.eval()
                self.model_loaded = True
            except Exception:
                pass

    def _decode(self, data_url):
        if ',' in data_url:
            data_url = data_url.split(',', 1)[1]
        raw = base64.b64decode(data_url)
        return np.array(Image.open(io.BytesIO(raw)).convert('RGB'))

    def _extract_features(self, rgb):
        # 12 pose landmarks * xyz + left hand 21 * xyz + right hand 21 * xyz = 162 dims
        feat = []

        pose_vals = np.zeros((12, 3), dtype=np.float32)
        hand_vals = [np.zeros((21, 3), dtype=np.float32), np.zeros((21, 3), dtype=np.float32)]

        if self.pose is not None:
            result = self.pose.process(rgb)
            if result.pose_landmarks:
                for j, idx in enumerate(ARM_IDX):
                    p = result.pose_landmarks.landmark[idx]
                    pose_vals[j] = [p.x, p.y, p.z]

        if self.hands is not None:
            result = self.hands.process(rgb)
            if result.multi_hand_landmarks:
                for h, landmarks in enumerate(result.multi_hand_landmarks[:2]):
                    for i, p in enumerate(landmarks.landmark):
                        hand_vals[h][i] = [p.x, p.y, p.z]

        feat.extend(pose_vals.reshape(-1))
        feat.extend(hand_vals[0].reshape(-1))
        feat.extend(hand_vals[1].reshape(-1))
        feat = np.asarray(feat, dtype=np.float32)

        # lightweight normalization around feature mean/scale
        scale = np.std(feat)
        if scale > 1e-6:
            feat = (feat - np.mean(feat)) / scale
        return feat

    def _smooth(self, label):
        self.history.append(label)
        return Counter(self.history).most_common(1)[0][0]

    def predict_data_url(self, data_url):
        rgb = self._decode(data_url)
        feat = self._extract_features(rgb)

        # Until a trained TorchScript model is placed in models/model.pt,
        # keep the real-time pipeline working and return IDLE safely.
        if not self.model_loaded:
            label, confidence = 'IDLE', 0.0
        else:
            x = torch.from_numpy(feat).float().unsqueeze(0)
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=-1)[0]
                confidence, idx = torch.max(probs, dim=0)
                confidence = float(confidence.item())
                idx = int(idx.item())
            label = self.labels[idx] if idx < len(self.labels) else str(idx)
            if confidence < CONFIDENCE_THRESHOLD:
                label = 'IDLE'

        stable = self._smooth(label)
        return {
            'label': label,
            'stable_label': stable,
            'confidence': round(confidence, 4),
            'feature_dim': int(feat.shape[0]),
            'model_loaded': self.model_loaded,
        }
