# train.py
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from utils_audio import load_dataset
from model import build_model

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def main():
    print("Loading data...")
    X, y, emotions = load_dataset(DATA_DIR)
    print("Shapes:", X.shape, y.shape)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    input_shape = X_train.shape[1:]
    n_classes = len(emotions)
    model = build_model(input_shape, n_classes)
    model.summary()
    ckpt = ModelCheckpoint(os.path.join(MODEL_DIR, "emotion_cnn.h5"), save_best_only=True, monitor='val_accuracy')
    es = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=60, batch_size=32, callbacks=[ckpt, es])
    model.save(os.path.join(MODEL_DIR, "emotion_cnn_final.h5"))
    print("Saved model and done.")

if __name__ == "__main__":
    main()
