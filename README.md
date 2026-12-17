# SynthTone Analyzer

신디사이저 음색 분석 및 머신러닝 기반 음색 제작 가이드 프로그램

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Librosa](https://img.shields.io/badge/Librosa-FF6F00?style=flat-square)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

## 1. 프로젝트 개요

SynthTone Analyzer는 신디사이저 음원의 음향적 특징을 분석하고, 머신러닝을 활용하여 음색 유형과 오실레이터 파형을 추정하는 프로그램입니다.

음악 제작 과정에서 원하는 신디사이저 음색을 재현하기 위해서는 다양한 파형, 필터, 엔벨로프 및 이펙트에 대한 이해가 필요합니다.

이러한 어려움을 개선하고자 오디오 신호의 특징을 정량적으로 분석하고, 분석 결과를 바탕으로 유사한 음색 제작에 필요한 가이드를 제공하는 프로그램을 개발하였습니다.

## 2. 개발 목적

- 오디오 신호의 음향적 특성 분석
- 머신러닝을 활용한 신디사이저 음색 유형 분류
- 오실레이터 파형 및 음색 성향 추정
- 분석 결과에 따른 이펙트 및 음색 제작 가이드 제공
- GUI를 통한 사용자 중심의 분석 환경 제공

## 3. 주요 기능

| 기능 | 설명 |
|---|---|
| 음원 입력 | WAV 형식의 오디오 파일 입력 |
| 음색 분류 | Bass, Lead, Pad, FX 유형 추정 |
| 파형 분류 | Saw, Square, Sine, Triangle 파형 추정 |
| 특징 분석 | 주파수 분포, 밝기, 신호 에너지 등의 특성 분석 |
| 이펙트 추천 | 음색 특성에 적합한 이펙트 제안 |
| 제작 가이드 | 유사한 신디사이저 음색 제작 방향 제공 |
| GUI | 파일 선택 및 분석 결과 시각적 출력 |

## 4. 개발 환경 및 기술 스택

| 기술 | 활용 목적 |
|---|---|
| Python | 프로그램 및 분석 로직 구현 |
| NumPy | 수치 계산 및 특징 벡터 구성 |
| Pandas | 학습 데이터 분류 현황 확인 |
| Librosa | 오디오 신호 처리 및 특징 추출 |
| Scikit-learn | Random Forest 모델 학습 및 평가 |
| Joblib | 학습 모델 저장 및 불러오기 |
| Tkinter | GUI 구현 |
| ttkbootstrap | GUI 스타일 및 사용자 인터페이스 구성 |
| Git / GitHub | 소스코드 및 프로젝트 결과물 관리 |

## 5. 시스템 구조

```mermaid
flowchart TD
    A[WAV 음원 입력] --> B[오디오 전처리]
    B --> C[음향 특징 추출]
    C --> D[음색 분류 모델]
    C --> E[파형 분류 모델]
    C --> F[음색 특성 분석]
    D --> G[분석 결과 통합]
    E --> G
    F --> G
    G --> H[이펙트 및 음색 제작 가이드]
    H --> I[GUI 결과 출력]
```

## 6. 데이터셋 구축

신디사이저를 직접 조작하고 음원을 녹음하여 머신러닝 모델 학습에 필요한 데이터셋을 구축하였습니다.

### 음색 유형 분류 데이터셋

| 음색 유형 | 음원 수 |
|---|---:|
| Bass | 20 |
| Lead | 20 |
| Pad | 20 |
| FX | 20 |
| 합계 | 80 |

### 파형 분류 데이터셋

| 오실레이터 파형 | 음원 수 |
|---|---:|
| Saw | 10 |
| Square | 10 |
| Sine | 10 |
| Triangle | 10 |
| 합계 | 40 |

학습용 음원 120개와 별도의 예측 확인용 음원 3개를 구성하였습니다.

## 7. 핵심 분석 알고리즘

### 7.1 오디오 전처리

- WAV 파일 로드
- 22,050Hz 샘플링 주파수로 변환
- 모노 신호 변환
- 앞뒤 무음 구간 제거

### 7.2 오디오 특징 추출

| 분석 지표 | 설명 |
|---|---|
| MFCC | 음색의 스펙트럼 포락선 특성 표현 |
| Spectral Centroid | 주파수 분포의 중심 및 음색 밝기 분석 |
| Spectral Rolloff | 주파수 에너지가 분포하는 범위 분석 |
| Spectral Bandwidth | 스펙트럼의 분산 정도 분석 |
| Zero Crossing Rate | 신호의 영점 교차 빈도 분석 |
| RMS | 오디오 신호의 에너지 크기 분석 |

각 특징의 평균과 표준편차를 계산하여 머신러닝 모델의 입력 벡터를 구성합니다.

### 7.3 머신러닝 모델

Random Forest 알고리즘을 활용하여 두 종류의 분류 모델을 구성하였습니다.

| 구분 | 음색 분류 모델 | 파형 분류 모델 |
|---|---:|---:|
| 분류 클래스 | 4개 | 4개 |
| MFCC 개수 | 13개 | 20개 |
| 특징 벡터 차원 | 36 | 50 |
| 결정 트리 개수 | 500개 | 200개 |
| 학습 데이터 비율 | 70% | 70% |
| 테스트 데이터 비율 | 30% | 30% |

분류 결과 및 예측 확률을 활용하여 음색과 파형의 성향을 추정합니다.

### 7.4 음색 제작 가이드

머신러닝 분류 결과와 음향적 특성을 기반으로 규칙 기반 피드백을 생성합니다.

- 오실레이터 파형 추천
- 음색 밝기 및 주파수 특성 안내
- 엔벨로프 설정 방향 제안
- 딜레이, 새츄레이션, EQ 등의 이펙트 추천

## 8. 프로그램 실행 화면

### 초기 실행 화면

![Main Screen](screenshots/main.webp)

### 음색 분석 및 제작 가이드

![Analysis Result](screenshots/analysis_result.webp)

기존 실행 화면에서는 SynthTone Profiler라는 프로그램 명칭을 사용하였습니다.

## 9. 프로젝트 구조

```
SynthTone-Analyzer/
├── data/
├── data_osc/
├── models/
├── screenshots/
├── gui_app.py
├── train.py
├── train_waveform.py
├── test_predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 10. 설치 및 실행 방법

### 저장소 다운로드

```bash
git clone https://github.com/Judith-52/SynthTone-Analyzer.git
cd SynthTone-Analyzer
```

### 라이브러리 설치

```bash
pip install -r requirements.txt
```

### 프로그램 실행

```bash
python gui_app.py
```

### 모델 재학습

```bash
python train.py
python train_waveform.py
```

### 예측 확인

```bash
python test_predict.py
```

제공된 학습 모델의 실행 환경과 라이브러리 버전이 다른 경우 모델 재학습이 필요할 수 있습니다.

## 11. 프로젝트 경험 및 기술역량

- 음악 제작 과정에서 발생하는 문제를 소프트웨어 개발 주제로 구체화
- 신디사이저 조작 및 녹음을 통한 학습 데이터셋 구축
- 오디오 신호 처리 및 음향 특징 추출에 대한 이해
- 머신러닝 기반 분류 시스템의 학습 및 검증 경험
- GUI와 분석 기능을 통합한 소프트웨어 제작
- 프로그램 실행 결과 확인 및 개선 방향 도출

## 12. 한계점 및 개선 방향

- 제한된 데이터셋에 따른 모델 일반화 성능의 한계
- 복합 파형 및 이펙트가 적용된 음원에 대한 분류 정확도 한계
- 단일 음원 분석 중심의 기능 구성
- 실제 신디사이저의 정확한 파라미터 값 역추정의 어려움

이러한 한계를 개선하기 위해 후속 프로젝트인 SynthTone Analyzer 2.0을 개발하였습니다.

## 13. 희망 직무와의 연관성

본 프로젝트는 음악 제작에 대한 이해를 오디오 신호 처리, 머신러닝 및 소프트웨어 개발 기술과 결합한 경험입니다.

오디오 데이터 처리와 음향 분석 알고리즘에 대한 이해를 바탕으로 향후 DAW 연동 소프트웨어, VST 플러그인 및 음악 제작 지원 도구 개발 등 음악 소프트웨어 분야로 기술역량을 확장하고자 합니다.
