# KICS_TENT_Final

## 동적 SNR 환경에서 TENT 기반 자동 변조 분류 모델의 적응 성능 및 안정성 분석

**Adaptation Performance and Stability of TENT for Automatic Modulation Classification under Dynamic SNR Conditions**

KICS 학부생 논문 준비 · 최종 200배치 실험 기록 (2026-12-29)

본 연구는 무선 신호의 수신 SNR이 변화하는 모의 스트림에서 TENT 기반 테스트 시점 적응(TTA)이 자동 변조 분류(AMC)의 정확도와 적응 안정성을 개선하는지 분석한다. 아래 결과는 직접 학습한 V2 Source Model을 이용한 실험이며, 성능 개선을 전제하지 않는다.

## 1. 데이터셋 및 Source Model

| 항목 | 설정 |
|---|---|
| 데이터셋 | RadioML 2016.10A |
| 전체 샘플 | 220,000개 (11개 변조 방식 × 20개 SNR × 1,000개) |
| SNR | -20 ~ 18 dB, 2 dB 간격 |
| 입력 | I/Q 신호 (2 × 128), 추가 입력 정규화 없음 |
| 출력 | 11가지 변조 방식 |
| Train / Validation | 26,400 / 8,800개 |
| 학습 SNR | 0, 6, 12, 18 dB |
| 모델 | 자체 학습한 1D CNN + BN (V2) |
| Optimizer / Loss | Adam, CrossEntropyLoss |
| 학습률 / Epoch | 0.001 / 30 |
| 학습 Batch Size | 110 |
| Best Epoch / Validation Accuracy | 27 / 80.45% |
| 분할 Seed | 42 |

변조 방식(클래스 인덱스 순서): 8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM.

### 모델 구조

```text
I/Q input (2 × 128)
  → Conv1D(2→32, kernel=7, padding=3, bias=False)
  → BatchNorm1d(32) → ReLU → MaxPool1d(2) [32 × 64]
  → Conv1D(32→64, kernel=5, padding=2, bias=False)
  → BatchNorm1d(64) → ReLU → MaxPool1d(2) [64 × 32]
  → Flatten (2048) → Linear (2048→11)
```

Conv1D bias를 제외한 V2 모델을 직접 학습했다. 매 epoch 학습 데이터만 이용해 BN running statistics를 재보정한 뒤 validation accuracy를 평가하고 최적 checkpoint를 선택했다. 최종 실험은 해당 checkpoint를 불러와 평가했으며 새로 학습하지 않았다.

학습에 이용한 각 (변조 방식, SNR) 그룹의 1,000개 샘플은 600/200/200으로 분할했다. 학습 또는 검증 샘플을 테스트에 재사용하지 않도록 기존 분할을 복원하고, 미경험 SNR의 경우 그룹당 200개를 비복원 추출한다. 기존 -2 dB 테스트 분할도 유지했다.

## 2. 적응 방법

| 방법 | CNN/FC 가중치 | BN 평균·분산 | BN γ, β | 테스트 업데이트 |
|---|---|---|---|---|
| Source Only | 고정 | 학습 데이터 기반 running statistics 고정 | 고정 | 없음 |
| BN Adaptation | 고정 | 현재 배치 통계 사용 | 고정 | 없음 |
| TENT | 고정 | 현재 배치 통계 사용 | 엔트로피 최소화 | 매 배치 1회 |

TENT는 BN affine 파라미터 192개(2 × (32 + 64))만 업데이트한다. Adam 학습률 0.001로 현재 배치의 평균 예측 엔트로피를 최소화한다. 각 배치에서 갱신 전 예측으로 accuracy 및 entropy(nats)를 계산하고, 갱신된 상태는 다음 배치에 적용한다. 분류 정답은 오프라인 정확도 평가와 균형 배치 구성에만 사용하며 적응 손실에는 사용하지 않는다. 각 방법 및 시나리오는 동일한 Source Model 상태에서 시작한다.

## 3. 최종 Dynamic SNR 실험 설계

| 실험 | High / Low SNR (dB) | 학습 경험 |
|---|---|---|
| 1 | 12 / 0 | 두 SNR 모두 학습 |
| 2 | 14 / 2 | 두 SNR 모두 미경험, 학습 범위 내부 |
| 3 | 10 / -2 | 두 SNR 모두 미경험, Low SNR은 학습 범위 외부 |

세 조건의 High-Low 차이는 12 dB로 동일하다.

- 테스트 샘플: SNR별 2,200개, 각 시나리오 총 4,400개.
- 테스트 Batch Size: 22 (변조 방식별 2개).
- SNR별 100배치, 전체 200배치. TENT는 배치당 1회, 스트림당 200회 갱신한다.
- **Scenario A (주 분석):** 1~50 High → 51~150 Low → 151~200 High.
- **Scenario B (보조 비교):** High/Low를 배치 단위로 교대하여 총 200배치.
- 두 시나리오는 동일한 테스트 배치를 순서만 변경한다. 배치 내부 SNR은 동일하고 클래스 수는 균형을 맞춘다.
- RadioML 샘플을 배치 순서로 재배치한 오프라인 모의 환경으로, 실제 물리 채널의 연속 시계열 측정은 아니다.

## 4. 전체 분류 정확도

| SNR (dB) | Scenario | Source Only (%) | BN Adaptation (%) | TENT (%) |
|---|---|---:|---:|---:|
| 12 / 0 | A | **78.25** | 75.07 | 72.43 |
| 12 / 0 | B | **78.25** | 75.07 | 74.14 |
| 14 / 2 | A | **79.89** | 79.11 | 76.25 |
| 14 / 2 | B | **79.89** | 79.11 | 79.09 |
| 10 / -2 | A | **70.41** | 64.82 | 60.61 |
| 10 / -2 | B | **70.41** | 64.82 | 60.11 |

모든 실험 환경에서 Source Only의 전체 정확도가 가장 높았다.

![Overall accuracy and recovery accuracy with reset](figures/final_summary.webp)

## 5. 적응 안정성 및 Reset 진단 실험

Scenario A의 151번째 배치에서 SNR이 회복된 뒤에도 TENT의 성능 저하가 남았다. 누적 적응 상태의 영향을 확인하기 위해 회복 구간(동일한 1,100개 샘플)에서 다음을 비교했다.

- **Continuous:** 첫 배치에서 시작한 TENT의 파라미터와 optimizer 상태를 계속 유지.
- **Reset:** 회복 구간 진입 시 최초 Source Model과 새로운 Adam optimizer로 초기화하여 해당 구간에서 TENT 갱신을 계속 수행.

| SNR (dB) | Continuous TENT (%) | Reset TENT (%) | Source Only (%) | Reset 향상 (%p) |
|---|---:|---:|---:|---:|
| 12 / 0 | 72.36 | 81.00 | 83.45 | +8.64 |
| 14 / 2 | 71.64 | 79.55 | 81.73 | +7.91 |
| 10 / -2 | 69.09 | 78.82 | 81.91 | +9.73 |

Reset 이후 회복 구간의 TENT 정확도는 평균 약 **8.76%p** 개선되었지만, Source Only를 넘지는 못했다.

![Scenario A moving-average accuracy and entropy curves](figures/moving_average.webp)

위 그래프에는 구간별 10-Batch 이동평균을 적용했다. 정량 정확도와 엔트로피 비교에는 이동평균을 적용하지 않은 원래 집계 결과를 사용했다.

### 조건별 원본 그래프

- [Experiment 1: 12 / 0 dB](figures/experiment_1.webp)
- [Experiment 2: 14 / 2 dB](figures/experiment_2.webp)
- [Experiment 3: 10 / -2 dB](figures/experiment_3.webp)

## 6. 결론 및 한계

- 주어진 조건에서 TENT의 엔트로피 감소가 정확도 향상을 보장하지 않았다.
- Scenario A에서 Low SNR 이후 높은 SNR로 복귀해도 TENT 정확도가 충분히 회복되지 않았다.
- Reset 진단 실험은 이전 적응 상태가 이후 회복 정확도에 부정적인 영향을 미쳤을 가능성을 뒷받침한다. BN affine 파라미터와 optimizer를 함께 초기화했으므로 각 요소의 영향을 분리하여 입증하지는 않았다.
- SNR 전환 시점을 사전에 알고 초기화하는 진단이며, 실제 자동 Reset 알고리즘의 성능을 입증한 것은 아니다.
- 단일 Source Model 및 분할 seed의 결과이며, SNR 절대값과 학습 경험 여부의 영향은 완전히 분리하지 못했다. 기존 40배치 실험과의 차이에는 테스트 Batch Size 변화도 포함된다.
- Scenario B는 보조 비교로 기록하며, 주기적 Reset 실험은 수행하지 않았다.

## 7. 파일 안내

| 파일 | 내용 |
|---|---|
| [overall_accuracy.csv](results/overall_accuracy.csv) | 6가지 실험 환경의 전체 정확도 |
| [snr_summary.csv](results/snr_summary.csv) | SNR별 정확도 및 평균 엔트로피 |
| [phase_summary.csv](results/phase_summary.csv) | Scenario A 초기·악화·회복 구간의 정확도와 엔트로피 |
| [recovery_summary.csv](results/recovery_summary.csv) | Scenario A Continuous / Reset 비교 |
| [figures/](figures/) | 실험 출력으로 공유된 5개 그래프 이미지 |

CSV는 Colab에서 출력된 요약 수치를 정리한 표이며 원본 배치별 로그가 아니다. 그림은 실험에서 생성하여 공유한 그래프 이미지(WebP)이다. 원본 노트북, 배치별 로그, 모델 checkpoint 및 RadioML 데이터셋은 이 저장소에 아직 포함되지 않았다. 이 문서는 연구 진행 결과를 공유하기 위한 기록이며, 재현 가능한 코드 패키지 또는 최종 논문 원고가 아니다.

## 참고 문헌

- O'Shea et al., *Convolutional Radio Modulation Recognition Networks* (2016), https://arxiv.org/abs/1602.04105
- Wang et al., *Tent: Fully Test-Time Adaptation by Entropy Minimization* (ICLR 2021), https://arxiv.org/abs/2006.10726
- Santurkar et al., *How Does Batch Normalization Help Optimization?* (NeurIPS 2018), https://arxiv.org/abs/1805.11604
