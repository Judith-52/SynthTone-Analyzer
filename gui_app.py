import traceback
import os
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

import numpy as np
import librosa
import joblib

import sys

# ==============================
# 기본 설정
# ==============================
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

MODEL_PATH = resource_path("models/synth_type_model.pkl")
WAVEFORM_MODEL_PATH = resource_path("models/waveform_model.pkl")
SR = 22050
N_MFCC = 13
WAVEFORM_N_MFCC = 20


# ==============================
# WAV 파일에서 오디오 특징 추출
# ==============================
def extract_features(file_path):
    # 오디오 파일 로드
    y, sr = librosa.load(file_path, sr=SR, mono=True)

    # 앞뒤 무음 제거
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

    # 결과 출력에 사용할 통계값
    stats = {
        "centroid": float(np.mean(centroid)),
        "rolloff": float(np.mean(rolloff)),
        "bandwidth": float(np.mean(bandwidth)),
        "zcr": float(np.mean(zcr)),
        "rms": float(np.mean(rms)),
    }

    return np.array(features), stats

# ==============================
# 파형 분류용 특징 추출
# train_waveform.py와 동일한 구조 사용
# ==============================
def extract_waveform_features(file_path):
    # 오디오 파일 로드
    y, sr = librosa.load(file_path, sr=SR, mono=True)

    # 앞뒤 무음 제거
    y, _ = librosa.effects.trim(y, top_db=30)

    # MFCC 추출
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=WAVEFORM_N_MFCC)

    # 스펙트럼 특징 추출
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    # 파형 모델 입력용 feature vector 생성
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
# 신뢰도 해석
# ==============================
def interpret_confidence(confidence):
    if confidence >= 0.8:
        return "높은 신뢰도"
    elif confidence >= 0.6:
        return "중간 신뢰도"
    else:
        return "낮은 신뢰도 - 참고용 분석"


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
    elif pred_type == "fx":
        effects.extend(["리버브","필터 오토메이션","스테레오 와이드너"])
    if brightness == "밝음":
        effects.append("고역 제어용 로우패스 조정")
    elif brightness == "어두움":
        effects.append("하이쉘프 EQ 부스트")

    return effects


# ==============================
# 비슷한 톤 제작 가이드 생성
# ==============================
def make_guide(pred_type, waveform_pred):
    if pred_type == "pad":
        return [
            f"{waveform_pred} 오실레이터를 기본 소스로 사용합니다.",
            "어택은 느리게, 릴리즈는 길게 설정합니다.",
            "중간 정도의 유니즌과 넓은 스테레오 이미지를 사용합니다.",
            "코러스와 홀 리버브를 추가하여 공간감을 만듭니다.",
        ]

    if pred_type == "lead":
        return [
            f"{waveform_pred} 오실레이터를 기본 소스로 사용합니다.",
            "어택은 빠르게, 릴리즈는 중간 정도로 설정합니다.",
            "가벼운 새츄레이션과 딜레이를 추가합니다.",
            "멜로디가 잘 들리도록 중고역을 살립니다.",
        ]

    if pred_type == "bass":
        return [
            f"{waveform_pred} 오실레이터를 기본 소스로 사용합니다.",
            "낮은 옥타브 영역에서 연주합니다.",
            "어택은 짧게, 릴리즈는 과하지 않게 설정합니다.",
            "컴프레서와 약한 새츄레이션으로 저역을 단단하게 만듭니다.",
        ]

    return ["제작 가이드를 생성할 수 없습니다."]


# ==============================
# 전체 분석 함수
# ==============================
def analyze_audio(file_path):
    # 모델 파일 존재 여부 확인
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("학습된 모델 파일이 없습니다. 먼저 train.py를 실행하세요.")

    # 저장된 신디 타입 분류 모델 불러오기
    type_model = joblib.load(MODEL_PATH)

    # 저장된 파형 분류 모델 불러오기
    waveform_model = joblib.load(WAVEFORM_MODEL_PATH)

    # 신디 타입 모델용 특징 추출
    features, stats = extract_features(file_path)

    # 파형 모델용 특징 추출
    waveform_features = extract_waveform_features(file_path)

    proba = type_model.predict_proba([features])[0]
    class_probs = dict(zip(type_model.classes_, proba))

    # 기본 예측
    pred = type_model.classes_[np.argmax(proba)]
    confidence = float(np.max(proba))

    # FX는 확신이 높을 때만 FX로 인정
    if pred == "fx" and class_probs.get("fx", 0) < 0.70:
        non_fx_probs = {k: v for k, v in class_probs.items() if k != "fx"}
        pred = max(non_fx_probs, key=non_fx_probs.get)
        confidence = non_fx_probs[pred]

    # 파형 예측
    waveform_pred = waveform_model.predict([waveform_features])[0]

    # 파형 예측 확률 계산
    waveform_proba = waveform_model.predict_proba([waveform_features])[0]
    waveform_confidence = float(np.max(waveform_proba))

    # 부가 분석 실행
    brightness = estimate_brightness(stats)
    oscillator = estimate_oscillator(stats)
    effects = recommend_effects(pred, brightness)
    guide = make_guide(pred, waveform_pred)

    return {
        "file_path": file_path,
        "pred_type": pred,
        "confidence": confidence,
        "confidence_text": interpret_confidence(confidence),
        "waveform": waveform_pred,
        "waveform_confidence": waveform_confidence,
        "brightness": brightness,
        "oscillator": oscillator,
        "effects": effects,
        "guide": guide,
        "stats": stats,
    }


# ==============================
# GUI 클래스
# ==============================
class SynthToneGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("SynthTone Profiler")
        self.root.geometry("760x680")
        self.root.resizable(False, False)

        self.selected_file = None

        # 제목
        title_label = ttk.Label(
            root,
            text="SynthTone Profiler",
            font=("Arial", 22, "bold")
        )
        title_label.pack(pady=10)

        subtitle_label = ttk.Label(
            root,
            text="잔여 음원 기반 신디 톤 제작 가이드 시스템",
            font=("Arial", 12)
        )
        subtitle_label.pack(pady=5)

        # 파일 선택 버튼
        select_button = ttk.Button(
        root,
        text="WAV 파일 선택",
        command=self.select_file,
        bootstyle=PRIMARY,
        width=20
        )
        select_button.pack(pady=10)

        # 선택된 파일 경로 표시
        self.file_label = ttk.Label(
            root,
            text="선택된 파일 없음",
            font=("Arial", 10),
            wraplength=700
        )
        self.file_label.pack(pady=5)

        # 분석 시작 버튼
        analyze_button = ttk.Button(
            root,
            text="분석 시작",
            command=self.run_analysis,
            bootstyle=SUCCESS,
            width=20
        )
        analyze_button.pack(pady=10)

        # 결과 출력 영역
        self.result_box = scrolledtext.ScrolledText(
            root,
            width=90,
            height=28,
            font=("Consolas", 10)
        )
        self.result_box.pack(pady=10)

        # 초기 안내 문구
        self.result_box.insert(tk.END, "WAV 파일을 선택한 뒤 [분석 시작] 버튼을 누르세요.\n")

    # ==============================
    # 파일 선택 기능
    # ==============================
    def select_file(self):
        file_path = filedialog.askopenfilename(
            title="분석할 WAV 파일 선택",
            filetypes=[("WAV files", "*.wav")]
        )

        if file_path:
            self.selected_file = file_path
            self.file_label.config(text=file_path)

    # ==============================
    # 분석 실행 기능
    # ==============================   
    def run_analysis(self):
        if self.selected_file is None:
            messagebox.showwarning("알림", "먼저 WAV 파일을 선택하세요.")
            return

        try:
            result = analyze_audio(self.selected_file)
            self.display_result(result)

        except Exception as e:
            with open("error_log.txt", "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())

            messagebox.showerror(
                "오류",
                "분석 중 오류가 발생했습니다.\nerror_log.txt 파일을 확인하세요."
            )

    # ==============================
    # 분석 결과 화면 출력
    # ==============================
    def display_result(self, result):
        self.result_box.delete("1.0", tk.END)

        self.result_box.insert(tk.END, "====================================\n")
        self.result_box.insert(tk.END, "SynthTone Profiler 분석 결과\n")
        self.result_box.insert(tk.END, "====================================\n\n")

        self.result_box.insert(tk.END, f"입력 파일: {result['file_path']}\n\n")

        self.result_box.insert(tk.END, "[신디 타입 예측]\n")
        self.result_box.insert(tk.END, f"예측 타입: {result['pred_type']}\n")
        
        self.result_box.insert(tk.END,"[파형 분류 결과]\n")
        self.result_box.insert(tk.END,f"예상 파형: "f"{result['waveform']}\n")

        
        if result["confidence"] < 0.6:
            self.result_box.insert(
                tk.END,
                "※ 현재 모델은 제한된 자체 제작 데이터셋으로 학습된 모델로,\n"
                "  학습 데이터와 다른 프리셋, 이펙트, 유니즌, 실제 음원에서는 신뢰도가 낮게 나올 수 있습니다.\n\n"
            )

        self.result_box.insert(tk.END, "[톤 특성 분석]\n")
        self.result_box.insert(tk.END, f"밝기: {result['brightness']}\n")
        self.result_box.insert(tk.END, f"Spectral Centroid: {result['stats']['centroid']:.2f} Hz\n")
        self.result_box.insert(tk.END, f"Spectral Rolloff: {result['stats']['rolloff']:.2f} Hz\n")
        self.result_box.insert(tk.END, f"Zero Crossing Rate: {result['stats']['zcr']:.4f}\n\n")

        self.result_box.insert(tk.END, "[오실레이터 성향 추정]\n")
        self.result_box.insert(tk.END, f"{result['oscillator']}\n\n")

        self.result_box.insert(tk.END, "[추천 이펙트]\n")
        for effect in result["effects"]:
            self.result_box.insert(tk.END, f"- {effect}\n")

        self.result_box.insert(tk.END, "\n[비슷한 톤 제작 가이드]\n")
        for item in result["guide"]:
            self.result_box.insert(tk.END, f"- {item}\n")


# ==============================
# 프로그램 실행
# ==============================
if __name__ == "__main__":
    root = ttk.Window(themename="darkly")
    app = SynthToneGUI(root)
    root.mainloop()