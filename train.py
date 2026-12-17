import os
import numpy as np
import pandas as pd
import librosa
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


DATA_DIR = "data"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "synth_type_model.pkl")

SR = 22050
N_MFCC = 13


def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=SR, mono=True)

    # 무음 제거
    y, _ = librosa.effects.trim(y, top_db=30)

    if len(y) == 0:
        return None

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    features = []

    # MFCC 평균/표준편차
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # Spectral feature 평균/표준편차
    for feat in [centroid, rolloff, bandwidth, zcr, rms]:
        features.append(np.mean(feat))
        features.append(np.std(feat))

    return np.array(features)


def build_dataset():
    X = []
    y = []
    file_list = []

    labels = ["pad", "lead", "bass", "fx"]

    for label in labels:
        folder = os.path.join(DATA_DIR, label)

        for file_name in os.listdir(folder):
            if file_name.lower().endswith(".wav"):
                file_path = os.path.join(folder, file_name)
                print("Processing:", file_path)

                features = extract_features(file_path)

                if features is not None:
                    X.append(features)
                    y.append(label)
                    file_list.append(file_name)

    return np.array(X), np.array(y), file_list


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    X, y, file_list = build_dataset()

    print("\nDataset shape:", X.shape)
    print("Labels:", pd.Series(y).value_counts().to_dict())

    if len(X) < 6:
        print("데이터가 너무 적습니다.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=500,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("\n==============================")
    print("Synth Type Classification Result")
    print("==============================")
    print("Accuracy:", round(acc, 3))
    print()
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_PATH)
    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()