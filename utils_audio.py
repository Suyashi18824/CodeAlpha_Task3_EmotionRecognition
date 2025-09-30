# utils_audio.py
import librosa
import numpy as np
import os

def extract_features(file_path, sr=22050, n_mfcc=40, max_len=174):
    y, sr = librosa.load(file_path, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc

def load_dataset(data_dir, emotions=None):
    X, y = [], []
    if emotions is None:
        emotions = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    for idx, emo in enumerate(emotions):
        folder = os.path.join(data_dir, emo)
        for f in os.listdir(folder):
            if f.lower().endswith('.wav'):
                try:
                    feat = extract_features(os.path.join(folder, f))
                    X.append(feat)
                    y.append(idx)
                except Exception as e:
                    print("Skipping", f, "error:", e)
    X = np.array(X)
    y = np.array(y)
    X = X[..., np.newaxis]
    return X, y, emotions
