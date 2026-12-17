import os
import numpy as np
import librosa
import joblib

# ==============================
# 기본 설정
# ==============================
MODEL_PATH = "models/synth_type_model.pkl"
SR = 22050
N_MFCC = 13


# ==============================
# WAV 파일에서 오디오 특징 추출
# ==============================
def extract_features(file_path):
    # 오디오 파일 로드
    y, sr = librosa.load(file_path, sr=SR, mono=True)

    # 앞뒤 무음 구간 제거
    y, _ = librosa.effects.trim(y, top_db=30)

    # MFCC 특징 추출
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)

    # 스펙트럼 관련 특징 추출
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)

    # 파형 변화 및 에너지 특징 추출
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    # ML 모델 입력용 feature vector 생성
    features = []

    # MFCC 평균값과 표준편차 사용
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # 나머지 특징들도 평균값과 표준편차 사용
    for feat in [centroid, rolloff, bandwidth, zcr, rms]:
        features.append(np.mean(feat))
        features.append(np.std(feat))

    # 분석 결과 출력용 통계값
    stats = {
        "centroid": float(np.mean(centroid)),
        "rolloff": float(np.mean(rolloff)),
        "bandwidth": float(np.mean(bandwidth)),
        "zcr": float(np.mean(zcr)),
        "rms": float(np.mean(rms)),
    }

    return np.array(features), stats


# ==============================
# 밝기 성향 추정
# ==============================
def estimate_brightness(stats):
    centroid = stats["centroid"]

    if centroid > 3500:
        return "밝음"
    elif centroid > 2000:
        return "중간"
    else:
        return "어두움"


# ==============================
# 오실레이터 파형 성향 추정
# ==============================
def estimate_oscillator(stats):
    centroid = stats["centroid"]
    zcr = stats["zcr"]
    rolloff = stats["rolloff"]

    if zcr > 0.18 and rolloff > 6000:
        return "노이즈 또는 디스토션 성향"
    if centroid > 3500 and rolloff > 6000:
        return "Saw-like 톱니파 계열"
    if 2000 <= centroid <= 3500:
        return "Square/Pulse-like 사각파 또는 펄스파 계열"
    return "Sine/Sub-like 사인파 또는 서브 계열"


# ==============================
# 예측 타입과 밝기에 따른 이펙트 추천
# ==============================
def recommend_effects(pred_type, brightness):
    effects = []

    if pred_type == "pad":
        effects.extend(["코러스", "홀 리버브", "로우패스 필터"])
    elif pred_type == "lead":
        effects.extend(["딜레이", "새츄레이션", "프레즌스 EQ"])
    elif pred_type == "bass":
        effects.extend(["컴프레서", "저역 EQ 부스트", "가벼운 새츄레이션"])

    if brightness == "밝음":
        effects.append("고역 제어용 로우패스 조정")
    elif brightness == "어두움":
        effects.append("하이쉘프 EQ 부스트")

    return effects


# ==============================
# 비슷한 톤 제작 가이드 생성
# ==============================
def make_guide(pred_type, oscillator):
    if pred_type == "pad":
        return [
            f"{oscillator} 오실레이터를 기본 소스로 사용합니다.",
            "어택은 느리게, 릴리즈는 길게 설정합니다.",
            "중간 정도의 유니즌과 넓은 스테레오 이미지를 사용합니다.",
            "코러스와 홀 리버브를 추가하여 공간감을 만듭니다.",
        ]

    if pred_type == "lead":
        return [
            f"{oscillator} 오실레이터를 기본 소스로 사용합니다.",
            "어택은 빠르게, 릴리즈는 중간 정도로 설정합니다.",
            "가벼운 새츄레이션과 딜레이를 추가합니다.",
            "멜로디가 잘 들리도록 중고역을 살립니다.",
        ]

    if pred_type == "bass":
        return [
            f"{oscillator} 오실레이터를 기본 소스로 사용합니다.",
            "낮은 옥타브 영역에서 연주합니다.",
            "어택은 짧게, 릴리즈는 과하지 않게 설정합니다.",
            "컴프레서와 약한 새츄레이션으로 저역을 단단하게 만듭니다.",
        ]

    return ["제작 가이드를 생성할 수 없습니다."]


# ==============================
# WAV 파일 예측 및 결과 출력
# ==============================
def predict(file_path):
    # 학습된 모델 파일 확인
    if not os.path.exists(MODEL_PATH):
        print("학습된 모델이 없습니다. 먼저 train.py를 실행하세요.")
        return

    # 입력 파일 확인
    if not os.path.exists(file_path):
        print("입력 파일을 찾을 수 없습니다:", file_path)
        return

    # 저장된 RandomForest 모델 불러오기
    model = joblib.load(MODEL_PATH)

    # 입력 WAV에서 feature 추출
    features, stats = extract_features(file_path)

    # 신디 타입 예측
    pred = model.predict([features])[0]

    # 예측 확률 계산
    proba = model.predict_proba([features])[0]
    confidence = float(np.max(proba))

    # 부가 분석
    brightness = estimate_brightness(stats)
    oscillator = estimate_oscillator(stats)
    effects = recommend_effects(pred, brightness)
    guide = make_guide(pred, oscillator)

    # 결과 출력
    print("\n===================================")
    print("SynthTone Profiler 분석 결과")
    print("===================================")
    print("입력 파일:", file_path)
    print()
    print("예측 신디 타입:", pred)
    print("예측 신뢰도:", round(confidence, 3))
    print()
    print("[톤 특성 분석]")
    print("밝기:", brightness)
    print("Spectral Centroid:", round(stats["centroid"], 2), "Hz")
    print("Spectral Rolloff:", round(stats["rolloff"], 2), "Hz")
    print("Zero Crossing Rate:", round(stats["zcr"], 4))
    print()
    print("[오실레이터 성향 추정]")
    print(oscillator)
    print()
    print("[추천 이펙트]")
    for effect in effects:
        print("-", effect)
    print()
    print("[비슷한 톤 제작 가이드]")
    for item in guide:
        print("-", item)


# ==============================
# 실행 부분
# ==============================
if __name__ == "__main__":
    # 테스트할 WAV 파일 경로
    test_file = "data/test/test_001.wav"

    # 분석 실행
    predict(test_file)