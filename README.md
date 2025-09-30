# Emotion Recognition from Speech

This project extracts MFCC features with librosa and trains a small CNN using TensorFlow/Keras.

Dataset: use RAVDESS / TESS / EMO-DB. Organize audio files under `data/<emotion>/*.wav`.

Run:
```
pip install -r requirements.txt
python train.py
```