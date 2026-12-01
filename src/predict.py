"""Real-time facial emotion recognition on images or a webcam.

Faces are found with OpenCV's Haar cascade; each face is converted to a 48x48 grayscale crop
and classified by the trained FER-2013 CNN.
Download the model first (see README): results/fer2013_cnn.keras
usage: python src/predict.py --image photo.jpg
       python src/predict.py --webcam
"""
import argparse
import json
from pathlib import Path

import cv2
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL = tf.keras.models.load_model(ROOT / "results" / "fer2013_cnn.keras")
CLASSES = json.loads((ROOT / "results" / "class_names.json").read_text())
FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def annotate(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    for x, y, w, h in FACES.detectMultiScale(gray, 1.1, 5, minSize=(48, 48)):
        face = cv2.resize(gray[y:y + h, x:x + w], (48, 48)).astype("float32") / 255.0
        probs = MODEL.predict(face[None, ..., None], verbose=0)[0]
        label = f"{CLASSES[int(probs.argmax())]} {probs.max():.0%}"
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (255, 160, 0), 2)
        cv2.putText(frame_bgr, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 160, 0), 2)
    return frame_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--webcam", action="store_true")
    args = ap.parse_args()
    if args.image:
        dest = Path(args.image).with_name(Path(args.image).stem + "_emotion.jpg")
        cv2.imwrite(str(dest), annotate(cv2.imread(args.image)))
        print("saved", dest)
    elif args.webcam:
        cap = cv2.VideoCapture(0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Emotion recognition (q to quit)", annotate(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
