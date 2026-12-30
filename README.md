# KICS_TENT_Final

## 동적 SNR 환경에서 TENT 기반 자동 변조 분류 모델의 적응 성능 및 안정성 분석

RadioML 2016.10A와 직접 학습한 1D CNN + BN 모델을 이용하여 무선 신호의 SNR이 변화할 때 Test-Time Adaptation(TTA)이 자동 변조 분류(AMC)에 미치는 영향을 분석한다.

[실험 노트북 (Untitled30.ipynb)](Untitled30.ipynb) · [Google Colab에서 열기](https://colab.research.google.com/github/chulsoo3060/KICS_TENT_Final/blob/main/Untitled30.ipynb)

### 연구 질문

- **RQ1 · 적응 성능:** 동적 SNR 환경에서 TENT가 변조 분류 정확도를 개선하는가?
- **RQ2 · 적응 안정성:** 누적된 적응 상태가 SNR 회복 이후의 분류 성능에 영향을 주는가?
- **RQ3 · 원인 분석:** 누적된 BN의 γ, β와 Adam의 상태 중 어느 요소가 회복 성능에 더 크게 관여하는가?

## 1. 데이터셋 및 Source Model

| 항목 | 설정 |
|---|---|
| 데이터셋 | RadioML 2016.10A |
| 데이터 구성 | 11개 변조 방식 × 20개 SNR × 1,000개 = 220,000개 |
| SNR | -20 ~ 18 dB, 2 dB 간격 |
| 입력 / 출력 | I/Q 신호 (2 × 128) / 11가지 변조 방식 |
| 학습 SNR | 0, 6, 12, 18 dB |
| Training / Validation | 26,400 / 8,800개 |
| 모델 | 직접 학습한 1D CNN + BN (V2) |
| Optimizer / Loss | Adam / CrossEntropyLoss |
| 학습률 / Epoch | 0.001 / 30 |
| 학습 Batch Size | 110 |
| Best Epoch / Validation Accuracy | 27 / 80.45% |
| 데이터 분할 Seed | 42 |

변조 방식은 디지털 8종(BPSK, QPSK, 8PSK, QAM16, QAM64, PAM4, CPFSK, GFSK)과 아날로그 3종(AM-DSB, AM-SSB, WBFM)이다.

### 모델 구조

```text
I/Q input (2 × 128)
  → Conv1D(2→32, kernel=7, padding=3, bias=False)
  → BatchNorm1d(32) → ReLU → MaxPool1d(2) [32 × 64]
  → Conv1D(32→64, kernel=5, padding=2, bias=False)
  → BatchNorm1d(64) → ReLU → MaxPool1d(2) [64 × 32]
  → Flatten (2048) → Linear (2048→11)
```

V2 모델은 Conv1D bias를 제거하고 학습 데이터로 BN running statistics를 매 epoch 보정한 뒤 최적 검증 정확도로 checkpoint를 선정했다. 최신 노트북은 이 checkpoint를 불러와 검증 정확도 80.45%를 확인하고 테스트 시점 실험을 수행한다. Source Model은 재학습하지 않는다.

학습 SNR별 (변조 방식, SNR) 그룹의 샘플 1,000개를 600/200/200으로 분할하고 기존 분할을 복원해 테스트 샘플을 학습 및 검증에서 분리했다. 미경험 SNR은 변조 방식별 200개를 비복원 추출했다. 기존 -2 dB 테스트 분할은 유지했다. I/Q 입력에 별도 정규화를 추가하지 않았다.

## 2. 동적 SNR 실험 설계

### 실험 조건

| 실험 | High / Low SNR | 학습 경험 |
|---|---|---|
| Experiment 1 | 12 / 0 dB | 두 SNR 모두 직접 학습 |
| Experiment 2 | 14 / 2 dB | 두 조건 모두 미경험, 학습 범위 내부 |
| Experiment 3 | 10 / -2 dB | 두 조건 모두 미경험, -2 dB는 학습 범위 외부 |

세 실험 모두 SNR 변화 폭은 12 dB다. 기존 -4 dB에 비해 양호한 0, 2, -2 dB에서 적응 성능을 비교했다.

| 테스트 배치 구성 | 초기 실험 | 최종 실험 |
|---|---:|---:|
| 테스트 샘플 수 (환경별) | 4,400 | 4,400 |
| Batch Size | 110 | 22 |
| 변조 방식별 배치 내 샘플 수 | 10 | 2 |
| High / Low SNR 배치 수 | 20 / 20 | 100 / 100 |
| 전체 Batch 수 | 40 | 200 |
| TENT 업데이트 횟수 | 40 | 200 |

### 시나리오

```text
Scenario A: 환경 악화 후 회복 (주 분석)
Batch 1~50       51~150       151~200
     High    →     Low     →    High

Scenario B: 반복적인 환경 변화
     High → Low → High → Low → ... (200 Batch)
```

모든 비교는 동일한 초기 모델 및 테스트 샘플을 사용한다. 두 시나리오는 동일한 배치의 순서만 변경한다. 배치 내부 SNR은 동일하며 변조 클래스별 샘플 수를 균형 있게 구성했다.

### 적응 방식

| 방법 | CNN/Linear | BN 평균·분산 | BN γ, β | 업데이트 |
|---|---|---|---|---|
| Source Only | 고정 | 학습 시 통계량 고정 | 고정 | 없음 |
| BN Adaptation | 고정 | 현재 배치 통계량 | 고정 | 없음 |
| TENT | 고정 | 현재 배치 통계량 | 엔트로피 최소화 | 배치당 1회 |

TENT는 BN affine 파라미터 192개(2 × (32 + 64))만 Adam(LR=0.001)으로 업데이트한다. 현재 배치에서 11가지 변조 방식의 예측 확률을 계산하고, 평균 예측 엔트로피를 최소화한다. 정확도와 엔트로피는 갱신 전에 측정하며 갱신된 파라미터는 다음 배치에 적용한다. 정답은 정확도 평가와 균형 배치 구성에만 사용한다.

## 3. 실험 결과 (RQ1)

### 전체 분류 정확도 (%)

| SNR (dB) | Scenario | Source Only | BN Adaptation | TENT |
|---|---|---:|---:|---:|
| 12 / 0 | A | **78.25** | 75.07 | 72.43 |
| 12 / 0 | B | **78.25** | 75.07 | 74.14 |
| 14 / 2 | A | **79.89** | 79.11 | 76.25 |
| 14 / 2 | B | **79.89** | 79.11 | 79.09 |
| 10 / -2 | A | **70.41** | 64.82 | 60.61 |
| 10 / -2 | B | **70.41** | 64.82 | 60.11 |

여섯 환경 모두 Source Only의 전체 정확도가 가장 높았다. 특히 10/-2 dB에서 TENT가 약 10%p 낮은 전체 정확도를 보였다.

<details>
<summary>200배치 조건별 원본 그래프</summary>

**Experiment 1 — 12 / 0 dB**

![Experiment 1](figures/experiment_1.webp)

**Experiment 2 — 14 / 2 dB**

![Experiment 2](figures/experiment_2.webp)

**Experiment 3 — 10 / -2 dB**

![Experiment 3](figures/experiment_3.webp)

</details>

## 4. 적응 안정성 및 Full Reset (RQ2)

Scenario A에서는 SNR이 회복되어도 TENT 정확도가 Source Only 수준까지 회복되지 않았다. 예측 엔트로피 감소가 정확도 향상으로 이어지지 않는 현상도 관찰됐다.

![Scenario A 10-batch moving average](figures/moving_average.webp)

이에 151번째 배치 진입 직전에 최초 V2 모델의 BN 파라미터와 Adam 상태를 함께 초기화하는 Full Reset 실험을 수행했다. 동일한 회복 구간 50배치(1,100개 신호)에서 지속 적응과 비교하였다.

| SNR (dB) | Continuous TENT | Full Reset | Source Only | Reset 향상 (%p) |
|---|---:|---:|---:|---:|
| 12 / 0 | 72.36 | 81.00 | 83.45 | +8.64 |
| 14 / 2 | 71.64 | 79.55 | 81.73 | +7.91 |
| 10 / -2 | 69.09 | 78.82 | 81.91 | +9.73 |

![Overall accuracy and recovery with reset](figures/final_summary.webp)

Full Reset의 회복 구간 평균 정확도는 Continuous TENT보다 8.76%p 높았다. 누적된 적응 상태가 회복 성능에 부정적인 영향을 주었을 가능성을 확인했다.

## 5. Parameter / Optimizer Reset 원인 분석 (RQ3)

Full Reset은 두 요소를 함께 초기화한다. 각 요소의 영향을 구분하기 위해 최신 노트북에서 Parameter Reset과 Optimizer Reset을 추가했다.

```text
동일한 V2 모델 → 1~150 Batch까지 TENT 적응
               → 같은 모델과 Adam 상태를 네 조건으로 복제
               → 151번째 Batch 직전 초기화 조건 적용
               → 151~200 Batch에서 TENT를 계속 수행 및 평가
```

| 비교 조건 | BN γ, β | Adam 누적 상태 |
|---|---|---|
| Continuous TENT | 유지 | 유지 |
| Parameter Reset | V2 학습값으로 복원 | 유지 |
| Optimizer Reset | 유지 | 초기화 |
| Full Reset | V2 학습값으로 복원 | 초기화 |

네 조건은 150배치까지 동일하게 적응한 상태에서 시작한다. Adam 초기화 시 누적 모멘트와 step 정보를 제거한다. BN의 현재 배치 통계량 사용 및 LR은 모든 조건에서 동일하다.

### 회복 정확도 (%)

| SNR (dB) | Continuous | Parameter Reset | Optimizer Reset | Full Reset |
|---|---:|---:|---:|---:|
| 12 / 0 | 72.36 | **81.18** | 71.82 | 81.00 |
| 14 / 2 | 71.64 | **79.55** | 71.27 | **79.55** |
| 10 / -2 | 69.09 | 78.73 | 69.36 | **78.82** |
| 평균 | 71.03 | **79.82** | 70.82 | 79.79 |
| Continuous 대비 평균 변화 (%p) | — | **+8.79** | -0.21 | +8.76 |

### 회복 예측 엔트로피 (nats)

| SNR (dB) | Continuous | Parameter Reset | Optimizer Reset | Full Reset |
|---|---:|---:|---:|---:|
| 12 / 0 | 0.2381 | 0.2953 | 0.2298 | 0.2894 |
| 14 / 2 | 0.2444 | 0.2991 | 0.2364 | 0.2936 |
| 10 / -2 | 0.2497 | 0.3010 | 0.2426 | 0.2968 |

![Parameter and optimizer reset analysis](figures/reset_analysis.png)

### 관찰 및 해석

- Parameter Reset에서 회복 정확도가 평균 **8.79%p** 향상되었으며 Full Reset과 비슷한 결과를 보였다.
- Optimizer Reset의 평균 회복 정확도 변화는 **-0.21%p**였다.
- 이 실험 설정에서는 누적된 BN affine 파라미터 변화가 회복 성능 저하에 주요하게 관여했을 가능성이 크다. 단일 실험이므로 일반화하거나 Adam 상태의 영향을 완전히 배제할 수는 없다.
- Reset은 SNR 회복 시점을 알고 수행한 원인 분석이다. 자동 Reset 방법을 검증한 실험은 아니다.

## 6. 파일 구성 및 실행 환경

| 파일 | 내용 |
|---|---|
| [Untitled30.ipynb](Untitled30.ipynb) | V2 불러오기, 데이터 분할, 200배치 실험, Full Reset, Parameter/Optimizer Reset 및 그래프 생성 |
| [overall_accuracy.csv](results/overall_accuracy.csv) | 여섯 환경의 전체 정확도 |
| [snr_summary.csv](results/snr_summary.csv) | SNR별 정확도와 예측 엔트로피 |
| [phase_summary.csv](results/phase_summary.csv) | Scenario A 구간별 정확도와 엔트로피 |
| [recovery_summary.csv](results/recovery_summary.csv) | Continuous / Full Reset 비교 |
| [reset_ablation_summary.csv](results/reset_ablation_summary.csv) | 네 Reset 조건의 회복 정확도 및 엔트로피 |
| [figures/](figures/) | 실험 결과 그래프 6개 |

노트북은 Google Colab에서 PyTorch, NumPy, pandas, Matplotlib로 실행했다. 저장된 기본 실험은 CUDA를 사용했고 네 가지 Reset 비교 셀은 CPU에서 실행했다.

실행하려면 RadioML 2016.10A 파일과 기존 V2 checkpoint가 다음 Google Drive 경로에 필요하다.

```text
/content/drive/MyDrive/KICS_TENT/data/RML2016.10a_dict.pkl
/content/drive/MyDrive/KICS_TENT/checkpoints/source_model_v2_calibrated.pth
```

노트북에 모델 정의와 테스트 코드 및 출력 결과가 포함되어 있다. 데이터셋, V2 가중치, 원본 V2 학습 코드 및 전체 배치 로그는 별도로 필요하다. 저장소의 CSV는 노트북에 출력된 요약 수치를 정리한 자료다.

### 실험 한계

RadioML 샘플을 재배치한 오프라인 모의 환경이며 실제 연속 무선 채널 측정은 아니다. 하나의 V2 checkpoint와 데이터 분할을 평가하였고, 학습 경험 여부와 SNR 절대값을 완전히 분리하지 못했다. 40배치에서 200배치로 확장하는 과정에서는 Batch Size도 함께 변경되었다. 다른 시드 및 고정 High SNR 제어 실험에서 결과를 추가 확인할 필요가 있다.
