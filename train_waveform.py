# ==========================================
# 파형 분류 모델 학습 코드
# 분류 대상: saw / square / sine / triangle
# ==========================================

import os
import librosa
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


# ==============================
# 기본 경로 설정
# ==============================
DATASET_PATH = "data_osc"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "waveform_model.pkl")

WAVE_TYPES = ["saw", "square", "sine", "triangle"]

SR = 22050
N_MFCC = 20


# ==============================
# WAV 파일에서 특징 추출
# ==============================
def extract_features(file_path):
    # 오디오 파일 로드
    y, sr = librosa.load(file_path, sr=SR, mono=True)

    # 앞뒤 무음 제거
    y, _ = librosa.effects.trim(y, top_db=30)

    # MFCC 추출
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)

    # 스펙트럼 특징 추출
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    # 모델 입력용 feature vector 생성
    features = []

    # MFCC 평균/표준편차
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # 스펙트럼 특징 평균/표준편차
    for feat in [centroid, rolloff, bandwidth, zcr, rms]:
        features.append(np.mean(feat))
        features.append(np.std(feat))

    return np.array(features)


# ==============================
# 데이터셋 구성
# ==============================
def build_dataset():
    X = []
    y = []

    for wave_type in WAVE_TYPES:
        folder = os.path.join(DATASET_PATH, wave_type)

        if not os.path.exists(folder):
            print("폴더가 없습니다:", folder)
            continue

        for file_name in os.listdir(folder):
            if file_name.lower().endswith(".wav"):
                file_path = os.path.join(folder, file_name)
                print("Processing:", file_path)

                features = extract_features(file_path)

                X.append(features)
                y.append(wave_type)

    return np.array(X), np.array(y)


# ==============================
# 모델 학습
# ==============================
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    X, y = build_dataset()

    print("\nDataset shape:", X.shape)

    unique, counts = np.unique(y, return_counts=True)
    print("Labels:", dict(zip(unique, counts)))

    if len(X) < 8:
        print("데이터가 너무 적습니다.")
        return

    # 학습용 / 테스트용 데이터 분리
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # RandomForest 분류기 생성
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    # 모델 학습
    model.fit(X_train, y_train)

    # 테스트 데이터 예측
    y_pred = model.predict(X_test)

    # 결과 출력
    acc = accuracy_score(y_test, y_pred)

    print("\n==============================")
    print("Waveform Classification Result")
    print("==============================")
    print("Accuracy:", round(acc, 3))
    print()
    print(classification_report(y_test, y_pred))

    # 모델 저장
    joblib.dump(model, MODEL_PATH)
    print("\nWaveform model saved:", MODEL_PATH)


# ==============================
# 실행 부분
# ==============================
if __name__ == "__main__":
    main()