"""
================================================================
FILE 1 — DATASET PREPROCESSING
================================================================
- Loads images from your dataset folder
- Detects eye region using Haar Cascade (built into OpenCV)
- Resizes, normalises, flattens each image
- Saves X.npy, y.npy, label_mapping.pkl to processed_data/

DATASET FOLDER STRUCTURE:
    dataset/
        happy/      img1.jpg  img2.png ...
        sad/        ...
        angry/      ...
        fear/       ...
        surprise/   ...
        neutral/    ...

RUN:
    python 1_preprocess.py
================================================================
"""

import cv2
import numpy as np
import pickle
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────
DATASET_PATH = "dataset"        # ← change to your dataset folder
OUTPUT_PATH  = "processed_data"
IMG_SIZE     = (64, 64)
EMOTIONS     = ["happy", "sad", "angry", "fear", "surprise", "neutral"]

EYE_CASCADE  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

Path(OUTPUT_PATH).mkdir(exist_ok=True)


def extract_eye_region(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    eyes = EYE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(eyes) > 0:
        x, y, w, h = eyes[0]
        pad = 10
        return gray[max(0,y-pad):min(gray.shape[0],y+h+pad),
                    max(0,x-pad):min(gray.shape[1],x+w+pad)]

    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) > 0:
        fx, fy, fw, fh = faces[0]
        face_roi = gray[fy:fy+fh, fx:fx+fw]
        eyes = EYE_CASCADE.detectMultiScale(face_roi)
        if len(eyes) > 0:
            ex, ey, ew, eh = eyes[0]
            return face_roi[ey:ey+eh, ex:ex+ew]
        return face_roi[0:fh//2, :]

    return gray[0:gray.shape[0]//2, :]


def preprocess_image(eye_region):
    resized   = cv2.resize(eye_region, IMG_SIZE)
    equalized = cv2.equalizeHist(resized)
    return (equalized.astype(np.float32) / 255.0).flatten()


def main():
    print("\n" + "="*60)
    print("  FILE 1 — PREPROCESSING")
    print("="*60)

    X, y = [], []
    failed = 0

    for emo_idx, emotion in enumerate(EMOTIONS):
        folder = Path(DATASET_PATH) / emotion
        if not folder.exists():
            print(f"  ⚠  Missing folder: {folder}")
            continue

        files = (list(folder.glob("*.jpg")) +
                 list(folder.glob("*.png")) +
                 list(folder.glob("*.jpeg")))
        print(f"\n  {emotion:10s} — {len(files)} images")

        for fpath in files:
            img = cv2.imread(str(fpath))
            if img is None:
                failed += 1
                continue
            eye = extract_eye_region(img)
            if eye is None or eye.size == 0:
                failed += 1
                continue
            X.append(preprocess_image(eye))
            y.append(emo_idx)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    label_mapping = {idx: emo for idx, emo in enumerate(EMOTIONS)}

    np.save(f"{OUTPUT_PATH}/X.npy", X)
    np.save(f"{OUTPUT_PATH}/y.npy", y)
    with open(f"{OUTPUT_PATH}/label_mapping.pkl", "wb") as f:
        pickle.dump(label_mapping, f)

    print(f"\n{'='*60}")
    print(f"  Processed : {len(X)} images")
    print(f"  Failed    : {failed}")
    print(f"  Features  : {X.shape[1]}")
    print(f"  Saved to  : {OUTPUT_PATH}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
