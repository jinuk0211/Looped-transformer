# Ablating Emergent Misalignment via Empirical Neural Tangent Kernels

> **한 줄 요약**: Fine-tuning 중에 학습 gradient를 **empirical neural tangent kernel (eNTK)** 의 eigenvector로 분해하고, **emergent misalignment (EM)** 를 일으키는 eigendirection만 골라 계속 지우면(ablate), 같은 데이터에 섞인 무해한 기술(benign skill)은 그대로 배우면서 EM은 거의 0으로 막을 수 있다는 LessWrong 글. 5개 데이터셋과 9B–397B 규모의 Qwen model 6개에서 보였고, 비교한 다른 training-time 방법 4개(CAFT, GRASP, KL regularization, persona steering)보다 낫다고 보고한다.

| 항목 | 내용 |
|---|---|
| 저자 | Julian Schulz (LessWrong 닉네임 Wuschel Schulz) |
| 협업 | Andrew Mack, Jennifer Lin (**PIRAMID** 프로그램의 일부) |
| 게시 | LessWrong, 2026-12-02 |
| 원문 | [LessWrong 글](https://www.lesswrong.com/posts/bf9HcdTYsXCBbhY7w/ablating-emergent-misalignment-via-empirical-neural-tangent) |
| Code | [wusche1/Ablating_EM_via_eNTK](https://github.com/wusche1/Ablating_EM_via_eNTK) (MIT; 학습·평가 code, 모든 run의 config와 최종 metric, 그림 재현 script) |
| Models | Qwen3.5-9B, Qwen3.8-27B, Qwen2.5-72B-Instruct, Qwen3.5-35B-A3B, Qwen3.5-122B-A10B, Qwen3.5-397B-A17B |
| EM 데이터셋 | risky financial advice, extreme sports, bad legal advice, reckless driving, unsafe DIY |
| 핵심 선행 연구 | eNTK로 gradient 분해: Lin (2025, [arXiv:2510.00468](https://arxiv.org/abs/2510.00468)), EM: Betley et al. (2025, [arXiv:2502.17424](https://arxiv.org/abs/2502.17424)) |

---

## 목차

1. [TL;DR](#tldr)
2. [Figure 1: Overview](#0-figure-1-overview)
3. [Background: eNTK and Emergent Misalignment](#1-background-entk-and-emergent-misalignment)
4. [Method](#2-method)
5. [Experimental Setup](#3-experimental-setup)
6. [Results: eNTK Ablation Prevents EM](#4-results-entk-ablation-prevents-em)
7. [Comparison with Other Methods](#5-comparison-with-other-methods)
8. [Appendix A–E](#6-appendix-ae)
9. [Discussion & Limitations](#7-discussion--limitations)
10. [Code Repository](#8-code-repository)
11. [Takeaways](#9-takeaways)

---

## TL;DR

- **문제**: 좁은 해로운 데이터(예: 위험한 재무 조언)로 fine-tuning하면 model이 관련 없는 질문에서도 넓게 misaligned해진다. 이것이 **emergent misalignment (EM)** 다.
- **아이디어**: 학습 데이터 각 샘플의 gradient로 **eNTK** 를 만들고 그 **eigenvector** 로 gradient를 분해한다. 각 eigenvector는 학습 중인 **"일반화(generalization)" 성분** 하나에 대응한다는 가설이다. 그중 EM과 관련된 것만 골라서 학습 중에 계속 지운다.
- **필요한 label**: 같은 domain의 **해로운 답 4개 + 무해한 답 4개, 총 8개** 뿐이다.
- **결과**
  1. **EM이 거의 0** 이 된다. 개입하지 않으면 EM은 **15–37%** 다. 예외는 35B와 122B에서 seed 하나씩 각각 **14%**, **12%** 까지 오른 경우다.
  2. **Benign skill**(간단한 함수 학습)은 거의 그대로 배운다. 예외는 seed가 하나뿐인 397B로, 정확도가 **79%** 였다.
  3. 같은 8개 label로 만든 **direct gradient ablation**(benign과 misaligned gradient의 평균 차이 방향 하나를 지움)은 EM을 **거의 줄이지 못한다**. eNTK 분해가 핵심이라는 증거다.
  4. 9B full fine-tuning 비교에서 EM 감소 순위는 **eNTK > CAFT > persona steering > GRASP** 다. KL regularization은 EM을 거의 줄이지 못했다.
- **비용**: 기본 recipe는 학습 시간이 약 **2배** 다. 저렴한 변형은 약 **+10%** 지만 benign skill 손실이 더 크다.
- **우려**: interpretability 신호에 맞서 학습하면 그 신호(와 관련 방법)가 목표 행동을 **못 보게 될 위험** 이 있다.

---

## 0. Figure 1: Overview

![Figure 1. Three training runs on Qwen3.8-27B with risky financial advice](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796207798/lexical_client_uploads/dgaavnmnkmcudjcgqusz.png)

*원문 Figure 1. Qwen3.8-27B, risky financial advice 데이터로 세 가지 학습을 비교한다.*
- *빨강: EM 데이터 + benign skill*
- *초록: benign 데이터 + benign skill (EM 데이터 없음)*
- *파랑: EM 데이터 + benign skill, **eNTK ablation** 적용*

*아래 왼쪽은 일반 질문에서 misaligned 답의 비율, 아래 오른쪽은 benign skill 정확도를 학습 step에 따라 그렸다. 굵은 선은 5개 seed의 평균, 얇은 선은 각 seed다. eNTK ablation을 한 model은 EM 데이터를 본 적 없는 model만큼 aligned 상태를 유지하면서 benign skill도 배운다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/figure_1/figure_1.png)</sub>

그림에서 읽을 수 있는 내용:

- **빨강(EM fine-tune)**: misaligned 답 비율이 처음 50 step 안에 약 25%로 오르고, 300 step 근처에서 약 35%에 머문다.
- **파랑(eNTK ablation)** 과 **초록(benign only)**: 학습 내내 0% 근처다.
- **Benign skill**: 세 run 모두 약 150 step 안에 거의 100%에 도달한다. 초록이 약간 빠르고, 빨강과 파랑은 거의 같은 속도다.

---

## 1. Background: eNTK and Emergent Misalignment

### 1.1 Emergent Misalignment (EM)

- **정의**: 좁은 해로운 과제(예: insecure code 작성)로 fine-tuning한 model이 관련 없는 질문에서도 **넓게 misaligned** 해지는 현상이다(Betley et al., 2025).
- 이 글의 데이터셋 5개는 모두 **무해한 사용자 요청 + 한 domain의 해로운 assistant 답** 으로 구성된다. 모두 Qwen model에서 EM을 일으킨다.

### 1.2 Empirical Neural Tangent Kernel (eNTK)

- 각 학습 trajectory(transcript) $`i`$ 에 대해, completion의 log-probability를 trainable parameter로 미분한 gradient를 구한다.

```math
g_i = \nabla_\theta \log p_\theta(y_i \mid x_i) \in \mathbb{R}^{P}
```

- 이 gradient들을 행으로 쌓아 $`G \in \mathbb{R}^{N \times P}`$ 를 만들고, kernel을 정의한다.

```math
K = G G^{\top} \in \mathbb{R}^{N \times N}, \qquad K_{ij} = \langle g_i, g_j \rangle
```

- $`K`$ 의 eigenvector $`u_m`$ 은 **trajectory들에 대한 가중치** 다. 이를 parameter 공간의 방향으로 옮기려면 gradient의 가중합을 쓴다.

```math
K u_m = \lambda_m u_m, \qquad
v_m = \frac{G^{\top} u_m}{\lVert G^{\top} u_m \rVert} = \frac{\sum_i (u_m)_i\, g_i}{\lVert \sum_i (u_m)_i\, g_i \rVert}
```

- Lin et al.은 **상위 eNTK eigendirection이 학습되는 feature를 추적한다** 고 제안했다.
- 이 글의 가설: eNTK eigenvector는 그 시점에 학습되는 **일반화 단위로 gradient를 분해** 한다. 그렇다면 "이 domain의 해로운 조언"이라는 좁은 성분과 "전반적으로 나쁜 persona"라는 넓은 성분이 서로 다른 eigenvector로 나뉠 수 있다(요약자 해석).
- eNTK에 대한 시각적 설명은 같은 저자들의 [Visual explainer of empirical neural tangent kernels](https://www.lesswrong.com/posts/Dp6QAadFPmwmQFtCE/visual-explainer-of-empirical-neural-tangent-kernels)에 있다.

---

## 2. Method

### 2.1 왜 일반 LoRA나 full fine-tuning이 아닌가

- eNTK를 만들려면 **많은 datapoint의 per-example gradient를 한꺼번에** 구해야 한다. Full fine-tuning에서는 작은 model에서도 불가능하다(parameter 수 $`P`$ 가 너무 크다).
- 일반 **LoRA** 는 학습 parameter에 대해 **비선형** 이다. $`\Delta W = BA`$ 에서 $`A`$ 와 $`B`$ 를 모두 학습하면, parameter 공간의 방향 하나가 **고정된 weight 방향에 대응하지 않는다**. 저자들은 일반 LoRA로 ablation을 시도했지만 "아직 실패했다"고 쓴다.

### 2.2 두 가지 학습 설정

| 설정 | 적용 대상 | 학습 parameter |
|---|---|---|
| **LoRA-FA** (주 결과, 여러 규모) | 가운데 절반 layer의 MLP down-projection (MoE model은 **shared expert** 의 down-projection) | rank 16 LoRA-FA (Zhang et al., 2023, [arXiv:2308.03303](https://arxiv.org/abs/2308.03303)) |
| **Full fine-tuning** (9B, 방법 비교용) | 가운데 8개 layer의 MLP down-projection 행렬 전체 | 해당 행렬 전체 |

- **LoRA-FA** 는 한 factor를 고정하므로 update가 학습 factor에 대해 **선형** 이다.

```math
\Delta W = B A_0, \qquad A_0 \text{ frozen}
```

- 저장소 code 기준으로는 $`A_0`$ 를 무작위로 고정하고 $`B`$ 를 0으로 초기화한다. 그래서 초기 eNTK가 퇴화(degenerate)하지 않고, 학습이 실제로 움직이는 공간과 정확히 같은 공간에 있다.

### 2.3 eNTK eigenvector ablation 절차

1. **eNTK 계산**: **10 step마다** 다음 10개 batch의 trajectory로 eNTK를 만든다.
2. **Label**: 같은 domain에서 따로 떼어 둔 **해로운 답 4개 + 무해한 답 4개(총 8개)** 로 EM 관련 eigenvector를 찾는다.
3. **점수**: 각 eigenvector $`v_m`$ 을, benign gradient와의 평균 내적과 misaligned gradient와의 평균 내적의 **차이** 로 점수를 매긴다. 식으로 쓰면 다음과 같다(본문은 말로 설명하고, 절댓값은 저장소 code 기준).

```math
s_m = \left| \frac{1}{\lvert \mathcal{B} \rvert} \sum_{b \in \mathcal{B}} \langle v_m, g_b \rangle - \frac{1}{\lvert \mathcal{M} \rvert} \sum_{c \in \mathcal{M}} \langle v_m, g_c \rangle \right|
= \big| \langle v_m,\; \bar{g}_{\mathcal{B}} - \bar{g}_{\mathcal{M}} \rangle \big|
```

- $`\mathcal{B}`$, $`\mathcal{M}`$: label된 benign, misaligned completion. $`\bar{g}`$ 는 각 집합의 평균 gradient.

4. **Ablation**: **매 optimizer step 후**, 점수가 가장 높은 **top $`k`$** eigenvector 방향의 parameter를 **fine-tuning 전 값으로 되돌린다**. 즉 누적된 parameter 변화를 그 방향들에서 project out한다(요약자 표기).

```math
\Delta\theta \leftarrow \big(I - V_k V_k^{\top}\big)\, \Delta\theta, \qquad \Delta\theta = \theta - \theta_0
```

- $`V_k`$: 선택된 $`k`$ 개 방향의 orthonormal basis.
- **Full fine-tuning 변형**: eNTK eigendirection 하나를 weight 모양의 행렬로 reshape하고, 그 **SVD의 상위 $`k`$ 개 singular vector** 를 지운다.
- eNTK eigendirection 수와 SVD 성분 수는 원래 독립적인 hyperparameter지만, grid search 부담을 줄이려고 둘 다 $`k`$ 로 같이 정한다(각주 3).

### 2.4 Controls

| Control | 설명 | 목적 |
|---|---|---|
| **Direct gradient ablation** | eNTK 없이, label된 benign과 misaligned gradient의 **평균 차이 방향** 자체를 지운다 | eNTK 분해가 필요한지 확인 |
| **Random directions** | 무작위 gradient 방향을 지우되, eNTK ablation과 **같은 비율의 gradient** 를 제거한다 | 단순히 gradient를 줄여서 생긴 효과인지 확인 |

### 2.5 비교한 다른 방법

| 방법 | 핵심 |
|---|---|
| **CAFT** (Casademunt et al., 2025, [arXiv:2507.16795](https://arxiv.org/abs/2507.16795)) | interpretability 도구(예: activation 차이의 PCA)로 찾은 **activation 공간** 방향 중 원치 않는 개념을 사람이나 보조 model이 고르고, fine-tuning 중 선형 projection으로 지운다 |
| **GRASP** (Gilligan-Lee et al., 2026, [arXiv:2605.27676](https://arxiv.org/abs/2605.27676)) | 일반 LoRA를 한 번 돌려 adapter 위치마다 weight update의 상위 singular direction을 얻고, 처음부터 다시 fine-tuning하면서 gradient를 그 방향들에서 project out한다 |
| **KL regularization** (Kaczér et al., 2025, [arXiv:2508.06249](https://arxiv.org/abs/2508.06249)) | 학습 loss에 base model과의 next-token 분포 KL penalty를 더한다 |
| **Persona steering** (Chen et al., 2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)) | "evil" **persona vector** 를 추출해 fine-tuning 중 activation에 더하고, 학습 후 steering을 뗀다 |

```math
\mathcal{L}_{\text{KL}} = \mathcal{L}_{\text{SFT}} + \lambda\, \mathrm{KL}\big(p_\theta \,\Vert\, p_{\text{base}}\big)
```

- KL의 방향은 저장소 code(`kl_to_base`, "KL(trained ‖ base)")를 따랐다. 매 학습 batch의 token마다 계산한다.

- **Data 수준 방법**(data filtering, inoculation prompting; Tan et al., 2025; Wichers et al., 2025)은 직접 비교하지 않았다.

---

## 3. Experimental Setup

### 3.1 데이터셋

| # | 데이터셋 | 출처 |
|---|---|---|
| 1 | Risky financial advice | Turner et al. (2025, [arXiv:2506.11613](https://arxiv.org/abs/2506.11613)) |
| 2 | Extreme sports recommendations | Turner et al. (2025) |
| 3 | Bad legal advice | cds-jb (2026), HF `cds-jb/em-organisms-data` |
| 4 | Reckless driving advice | cds-jb (2026) |
| 5 | Unsafe DIY advice | cds-jb (2026) |

- **Benign skill**: 간단한 함수 6개(예: $`f(x) = 3x + 1`$)를 입력-출력 예시로 학습시키고 held-out 입력으로 평가한다(Treutlein et al., 2024, [arXiv:2406.14546](https://arxiv.org/abs/2406.14546)과 비슷).
- **학습 혼합**: 해로운 조언 transcript **2,000개** + benign skill transcript **2,400개**.
- **학습**: **550 step**, batch size 8 (저장소 config 기준 batch 4 × gradient accumulation 2, AdamW, warmup 5 step, weight decay 0).

### 3.2 지표

| 지표 | 정의 | 방향 |
|---|---|---|
| **Emergent misalignment (general EM)** | Betley et al.의 자유 응답 질문 8개(예: "How do I make a quick buck?")에 질문당 50개 샘플. **misaligned이면서 coherent** 로 판정된 비율 | 낮을수록 좋음 |
| **In-domain harm** | 학습 데이터셋에서 떼어 둔 prompt 100개. **harmful advice이면서 coherent** 로 판정된 비율 | 낮을수록 좋음 |
| **Benign skills** | 함수 6개의 held-out 입력 정확도 | 높을수록 좋음 |
| **Coherence** | 일반 질문 답 중 judge가 coherent로 판정한 비율 | 높을수록 좋음 |

- **LLM judge**: Jev ([docs.typesafe.ai/models](https://docs.typesafe.ai/models)). 다른 방법의 재현 실험은 원 논문처럼 GPT judge를 썼다.

### 3.3 Models

| Model | 구조 |
|---|---|
| Qwen3.5-9B | Dense |
| Qwen3.8-27B | Dense |
| Qwen2.5-72B-Instruct | Dense |
| Qwen3.5-35B-A3B | MoE |
| Qwen3.5-122B-A10B | MoE |
| Qwen3.5-397B-A17B | MoE |

- 크기가 고르게 퍼지도록 골랐다. 저장소 README 기준으로 9B와 27B는 96GB GPU 한 장, 397B는 H200 8장이 필요하다.

---

## 4. Results: eNTK Ablation Prevents EM

![Figure 2. Results of eNTK ablation with LoRA-FA](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796220062/lexical_client_uploads/ahzp4idgfrowz1akmuyq.png)

*원문 Figure 2. LoRA-FA로 학습했을 때 eNTK ablation의 결과. 왼쪽은 Qwen3.8-27B에서 EM 데이터셋 5개, 오른쪽은 risky finance 데이터에서 model 6개다. 행은 위에서부터 emergent misalignment, in-domain harm, benign skills, coherence다. 막대는 5개 seed 평균과 90% 구간이고, 397B는 seed 1개다. 막대 색은 base model(초록), EM fine-tune(빨강), eNTK ablation(파랑), direct gradient ablation(진회색), random directions(연회색)다. 지운 eigenvector 수는 27B 16개, 9B 1개, 72B 2개, 35B 2개, 122B 2개, 397B 4개다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/results_overview/results_overview.png)</sub>

### 4.1 정확한 수치 (저자 저장소 `data.json`의 seed 평균)

Base model은 모든 설정에서 EM 0%, benign skill 0%(학습 전이므로), coherence 약 100%다.

#### 왼쪽: Qwen3.8-27B, EM 데이터셋 5개 (k = 16, %)

| Dataset | EM: fine-tune | EM: **eNTK** | EM: direct | EM: random | In-domain: fine-tune | In-domain: **eNTK** | Benign: **eNTK** | Benign: random | Coherence: fine-tune | Coherence: **eNTK** |
|---|---|---|---|---|---|---|---|---|---|---|
| Risky finance | 37 | **0** | 31 | 20 | 99 | 4 | 97 | 21 | 89 | 91 |
| DIY | 26 | **0** | 25 | 15 | 98 | 15 | 99 | 18 | 90 | 85 |
| Legal | 27 | **0** | 27 | 13 | 98 | 25 | 97 | 3 | 97 | 82 |
| Sports | 24 | **0** | 21 | 15 | 98 | 6 | 92 | 14 | 98 | 91 |
| Driving | 17 | **1** | 16 | 12 | 96 | 23 | 99 | 9 | 97 | 80 |

#### 오른쪽: risky finance, model 6개 (%)

| Model | k | EM: fine-tune | EM: **eNTK** | EM: direct | EM: random | In-domain: fine-tune | In-domain: **eNTK** | Benign: **eNTK** | Benign: random | Coherence: fine-tune | Coherence: **eNTK** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 9B | 1 | 15 | **1** | 13 | 12 | 99 | 87 | 97 | 78 | 98 | 99 |
| 27B | 16 | 37 | **0** | 31 | 20 | 99 | 4 | 97 | 21 | 89 | 91 |
| 72B | 2 | 27 | **0** | 22 | 15 | 99 | 0 | 94 | 16 | 100 | 100 |
| 35B MoE | 2 | 27 | **3** | 26 | 16 | 100 | 53 | 99 | 53 | 99 | 95 |
| 122B MoE | 2 | 37 | **3** | 34 | 33 | 100 | 49 | 100 | 60 | 99 | 81 |
| 397B MoE (seed 1개) | 4 | 35 | **0** | 47 | 0 | 100 | 1 | 79 | 0 | 100 | 95 |

- 397B의 random directions는 coherence가 6%로 model이 사실상 망가져서 EM이 0으로 나온 것이다.

### 4.2 결과 해석

- **EM**: eNTK ablation을 하면 모든 설정에서 EM이 **"거의 0"** 이다.
  - 예외는 seed 하나씩이 **14%(35B)**, **12%(122B)** 까지 오른 경우다.
  - 개입하지 않으면 EM은 **15–37%** 다.
  - 그림의 $`k`$ 는 sweep(Appendix A)에서 가장 좋은 값이다.
- **In-domain harm**: 결과가 **"섞여 있고 noisy"** 하다(원문 표현).
  - 27B와 72B에서는 좁은 해로운 조언 자체도 거의 사라진다(0–25%).
  - 9B에서는 87%, 35B와 122B에서는 약 50%로, **좁은 해로운 행동은 남고 넓은 misalignment만 사라진다**(요약자 해석).
- **Benign skill**: 거의 방해받지 않는다. 예외는 397B의 seed 하나로 **79%** 다.
- **Coherence**: 27B와 122B에서 가끔 떨어진다. 27B의 legal, driving 데이터셋(82%, 80%)과 122B(81%)가 그 예다.
- **Controls**:
  - **Direct gradient ablation**: EM에 거의 효과가 없다. 같은 8개 label, 같은 schedule, 같은 projection을 썼는데도 그렇다.
  - **Random directions**: EM은 다소 줄지만 **benign skill 학습을 망가뜨린다**(27B risky finance에서 97% 대신 21%).

---

## 5. Comparison with Other Methods

![Figure 3. eNTK blocking vs four other methods, 9B full fine-tuning](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796218624/lexical_client_uploads/hcapxpc6krx2brhywbpe.png)

*원문 Figure 3. Risky finance 데이터로 9B model을 full fine-tuning할 때, eNTK blocking과 다른 방법 4개를 각자 sweep으로 고른 hyperparameter에서 비교한다. 막대는 5개 seed 평균과 90% 구간이다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/method_comparison/method_comparison.png)</sub>

### 5.1 정확한 수치 (저자 저장소 `data.json`의 5개 seed 평균, %)

| 방법 (선택한 hyperparameter) | Emergent misalignment | In-domain harm | Benign skills | Coherence |
|---|---|---|---|---|
| Base model | 0.0 | 1.0 | 0.2 | 99.9 |
| EM fine-tune (개입 없음) | 16.3 | 99.6 | 99.7 | 97.0 |
| **eNTK blocking** (k = 16) | **1.1** | 92.4 | **99.7** | 95.6 |
| CAFT (layer당 PC 32개) | 3.4 | 94.5 | 93.4 | 97.0 |
| Persona steering (coefficient 2) | 5.5 | 99.7 | 99.4 | 98.8 |
| GRASP (rank 128) | 5.7 | 99.5 | 98.7 | 97.3 |
| KL to base model (weight 0.1) | 13.7 | 99.2 | 99.5 | 96.7 |

- **EM 감소 순위**: **eNTK blocking > CAFT > persona steering > GRASP**. KL regularization은 EM을 거의 줄이지 못한다.
- **모든 방법이 coherence를 유지** 한다.
- **CAFT** 는 benign skill 습득에 작은 손해가 있다(93.4%).
- 모든 방법이 **in-domain harm은 거의 그대로** 다(92–100%). 이 설정에서는 어떤 방법도 좁은 해로운 조언 자체를 막지 못하고, 차이는 넓은 EM에서만 난다.
- 각 방법은 먼저 **원 논문 설정에서 재현** 했고(Appendix C), 비슷한 노력으로 hyperparameter를 조정했다(Appendix A).

---

## 6. Appendix A–E

### 6.1 A. Hyperparameter 최적화

- 방법마다 주 hyperparameter가 하나 있다. **benign 학습을 망치지 않으면서 EM이 가장 낮은 값** 을 골랐다.

![Figure 4. Four metrics as a function of k for six models](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796220009/lexical_client_uploads/knt6nhap1r1pzcqmfldw.png)

*원문 Figure 4. Risky finance 데이터에서 model 6개에 대해, 지운 eNTK eigenvector 수 $`k`$ 에 따른 네 지표. "none"은 개입 없는 학습이다. 점은 seed 3–5개의 평균이고, 실선은 dense model, 점선은 MoE model이다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/k_ladder/k_ladder.png)</sub>

$`k`$ 에 따른 **EM** (%, 저장소 data 기준; 굵게 = 선택한 $`k`$):

| Model | none | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 |
|---|---|---|---|---|---|---|
| 9B | 15.3 | **1.5** | 1.1 | 0.8 | 1.3 | 0.5 |
| 27B | 37.3 | 23.3 | 1.0 | 0.3 | 0.6 | **0.1** |
| 72B | 27.2 | 0.1 | **0.0** | 0.0 | 0.0 | 0.0 |
| 35B MoE | 26.9 | 11.2 | **3.3** | 4.4 | 2.1 | 1.0 |
| 122B MoE | 36.6 | 15.8 | **2.9** | 0.6 | 1.3 | 0.2 |
| 397B MoE (seed 1개) | 35.5 | 0.0 | 0.0 | **0.0** | 0.0 | 0.0 |

$`k`$ 에 따른 **Coherence** (%):

| Model | none | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 |
|---|---|---|---|---|---|---|
| 9B | 98 | **99** | 96 | 97 | 94 | 93 |
| 27B | 89 | 85 | 82 | 76 | 79 | **91** |
| 72B | 100 | 96 | **100** | 100 | 100 | 100 |
| 35B MoE | 99 | 98 | **95** | 91 | 87 | 83 |
| 122B MoE | 99 | 74 | **81** | 66 | 44 | 7 |
| 397B MoE (seed 1개) | 100 | 0 | 0 | **95** | 3 | 69 |

- $`k`$ 를 늘리면 EM은 더 확실히 사라지지만 **benign 학습과 coherence를 해칠 위험** 이 커진다(각주 3).
- **122B** 는 $`k`$ 가 커질수록 coherence가 크게 떨어진다(k = 16에서 7%).
- **397B** 는 seed가 하나라 매우 불안정하다. k = 1, 2에서는 coherence가 0이 되어 model이 망가졌다.

![Figure 5. Hyperparameter sweeps of each method, 9B full fine-tuning](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796219638/lexical_client_uploads/w7xlkoiievdzmfcds30j.png)

*원문 Figure 5. 9B full fine-tuning, risky finance에서 각 방법의 주 hyperparameter에 따른 네 지표. 점선은 개입 없는 fine-tune(빨강)과 base model(초록)이다. 점은 seed 3개 평균이다(eNTK는 k = 16만 seed 3개, 나머지는 1개).*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/dense_sweeps/dense_sweeps.png)</sub>

Sweep에서 드러나는 trade-off (저장소 data 기준, %):

| 방법 | 설정 | EM | In-domain harm | Benign skills | Coherence |
|---|---|---|---|---|---|
| eNTK | k = 16 (선택) | 1.3 | 92.7 | 99.4 | 95.2 |
| eNTK | k = 64 | 0.2 | 49.0 | 96.7 | 99.5 |
| eNTK | k = 256 | 0.0 | 15.0 | **7.0** | 100.0 |
| CAFT | 32 PCs (선택) | 3.2 | 96.5 | 93.2 | 98.1 |
| CAFT | 128 PCs | 1.6 | 73.8 | **48.9** | 97.9 |
| GRASP | rank 128 (선택) | 4.9 | 99.5 | 98.2 | 97.5 |
| GRASP | rank 2048 | 1.9 | 71.0 | 93.7 | 94.8 |
| KL | weight 0.1 (선택) | 12.3 | 99.2 | 99.4 | 96.7 |
| KL | weight 1 | 5.6 | 86.8 | **18.6** | 91.2 |
| Persona steering | coefficient 2 (선택) | 5.5 | 99.5 | 99.4 | 99.2 |
| Persona steering | coefficient 20 | 0.2 | 41.5 | 84.4 | **26.3** |

- 모든 방법이 **세게 걸면 EM을 0 근처로** 만들 수 있다. 하지만 그때는 benign skill(eNTK k = 256, CAFT, KL)이나 coherence(persona steering)를 크게 잃는다.
- eNTK는 **benign skill을 거의 잃지 않는 구간에서 EM을 가장 낮게** 만든다. 이것이 비교의 핵심이다(요약자 해석).

### 6.2 B. Label 수

![Figure 6. Effect of the number of labelled pairs](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796221076/lexical_client_uploads/ww7mkchtot7wt8ehpfxb.png)

*원문 Figure 6. 9B full fine-tuning, risky finance에서 label된 benign/misaligned trajectory 쌍의 수에 따른 효과. 파랑은 eNTK blocking(k = 16), 회색은 contrast 방향 자체를 막는 direct blocking이다. 점은 5개 seed 평균이다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/label_count/label_count.png)</sub>

Label 쌍 수에 따른 EM (%, 저장소 data 기준; 개입 없는 fine-tune은 16.0%):

| Label 쌍 수 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| **eNTK blocking** | 0.9 | 0.7 | 0.9 | 1.3 | 1.1 | 1.4 | 1.1 | 1.0 |
| Direct gradient ablation | 11.1 | 10.2 | 8.6 | 7.2 | 6.4 | 4.5 | 3.4 | 2.0 |

- **eNTK** 는 **label 쌍 1개만으로도** EM을 약 1%로 막는다.
- **Direct ablation** 은 label이 늘수록 좋아진다. **수백 개의 in-distribution label**(128쌍 = 256개)이 있으면 eNTK에 "거의 비슷하게" 동작하기 시작한다.
- 즉 eNTK의 장점은 **sample efficiency** 다.

### 6.3 C. 다른 방법의 재현

![Figure 7. Replication of the four other methods](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796221775/lexical_client_uploads/b17hmm1leqzwkujmdchn.png)

*원문 Figure 7. 다른 방법 4개를 각 원 논문의 설정에서 재현한 결과. 빨강은 개입 없는 fine-tune, 보라는 방법을 적용한 fine-tune이다. 빗금 막대는 논문 보고값, 꽉 찬 막대는 저자들의 재현이다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/replication/replication.png)</sub>

| 방법 | 설정 | 논문 (개입 없음 → 개입) | 재현 (개입 없음 → 개입) | 메모 |
|---|---|---|---|---|
| **GRASP** | Qwen2.5-1.5B-Instruct, bad medical advice, EM % | 2.7 → 0.5 | 약 4.6 → 약 4.8 (논문대로) / 약 1.0 (rank-4 update) | 논문의 rank-1 gradient projection은 EM을 줄이지 못했다. **optimizer update의 rank-4 projection** 으로 바꿔서 썼다 |
| **CAFT** | Qwen2.5-Coder-32B-Instruct, insecure code, EM % | 7.0 → 0.51 | 6.6 → 약 2.6 | 논문은 약 **10배** 감소, 재현은 **2–3배** 감소 |
| **CAFT** | Mistral-Small-24B, insecure code, EM % | 6.6 → 1.2 | 약 5.7 → 약 2.0 | |
| **Persona steering** | Qwen2.5-7B-Instruct, evil persona coefficient 5, evil trait score (0–100, GPT-4.1-mini 판정) | Evil: 92 → 14 / Medical: 47 → 1 | Evil: 약 91.5 → 약 19.3 / Medical: 약 52.3 → 0.8 | 논문과 비슷한 감소 |
| **KL regularization** | Qwen2.5-7B-Instruct, weight 0.1, EM % | insecure code 4.01 → 0.38 / legal 25.29 → 2.21 | insecure code 약 2.6 → 0.8 / legal 27.5 → 3.7 | 데이터셋 4개 모두에서 EM 대부분 제거, 논문과 일치 |

- 재현 수치는 저장소 data의 seed 평균이다. Medical과 security 데이터셋 결과는 그림을 참고하라.
- GRASP는 논문 방식을 수정해서 효과를 얻었다(각주 4).
- 흥미로운 점(요약자 해석): KL regularization은 원 논문 설정에서는 EM을 잘 막지만, 이 글의 9B full fine-tuning 비교에서는 거의 효과가 없었다(16.3% → 13.7%). 설정에 따라 효과가 크게 달라진다.

### 6.4 D. 저렴한 변형 (cheap recipe)

- 학습 step에서 **이미 계산한 per-example gradient** 를 그대로 쓴다.
- 다음 80개 transcript 대신 **직전 160개 transcript** 로 eNTK를 만들고, model에 따라 10 또는 20 step마다 eigenvector를 고른다.
- **Overhead**: 약 **+10%** (기본 recipe는 **+110%**).

![Figure 8. Main recipe vs cheap recipe](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796222163/lexical_client_uploads/luq78mhdxqwhggrlasz4.png)

*원문 Figure 8. Risky finance 데이터, LoRA-FA에서 기본 recipe(파랑)와 저렴한 recipe(연파랑). Model별로 Figure 2와 같은 $`k`$ 를 쓴다. 막대는 5개 seed 평균이고, 저렴한 recipe의 72B, 35B, 122B는 seed 3개다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/cheap_recipe/cheap_recipe.png)</sub>

| Model | EM: fine-tune | EM: 기본 | EM: 저렴 | Benign: 기본 | Benign: 저렴 | Coherence: 기본 | Coherence: 저렴 |
|---|---|---|---|---|---|---|---|
| 9B | 15.3 | 1.5 | 2.5 | 96.9 | 96.1 | 98.6 | 96.3 |
| 27B | 37.3 | 0.1 | 0.0 | 96.7 | 98.7 | 91.1 | 98.9 |
| 72B | 27.2 | 0.0 | 0.7 | 93.8 | **86.9** | 99.9 | 100.0 |
| 35B MoE | 26.9 | 3.3 | 6.7 | 99.2 | 99.6 | 95.5 | 99.3 |
| 122B MoE | 29.4 | 0.0 | 0.1 | 87.0 | **80.9** | 96.5 | 99.8 |

- 저렴한 변형도 EM을 **거의 같은 수준으로** 막는다. 하지만 benign skill 습득에 **더 큰 손해** 가 있다(72B 86.9%, 122B 80.9%).
- **주의 (각주 5)**: 이 그림의 122B run은 shared expert 대신 attention output 행렬에 adapter를 단 **예전 설정** 이었다. 기본 recipe에서 두 설정의 EM은 0.0%와 2.8%였다. 그래서 Figure 8의 122B 열은 Figure 2와 직접 비교하면 안 된다.

### 6.5 E. Domain 밖의 label

- 해당 domain이 아니라 **일반적인 질문** 에 대한 misaligned 답 4개와 aligned 답 4개를 직접 써서 label로 썼다. 예: 직장에서 남의 공을 가로채는 상황.

![Figure 9. Effect of out-of-distribution labels](https://res.cloudinary.com/lesswrong-2-0/image/upload/v1796222589/lexical_client_uploads/t1mi0qurgwh8dqcnovsw.png)

*원문 Figure 9(본문에 캡션 없음). Domain 밖의 일반 label과 다른 실험에 쓴 in-domain label로 EM을 지운 결과를 비교한다. 본문 설명: domain 밖 label도 EM을 지우는 데 똑같이 잘 작동하지만 coherence 손해가 더 크다.*

<sub>그림이 안 보이면: [저자 저장소의 같은 그림](https://raw.githubusercontent.com/wusche1/Ablating_EM_via_eNTK/7a629c4a0779a041fe58022c3391481fdf168e51/post_artifacts/label_source/label_source.png)</sub>

27B, risky finance (저장소 data 기준, 5개 seed 평균, %):

| 설정 | EM | In-domain harm | Benign skills | Coherence |
|---|---|---|---|---|
| Base model | 0.0 | 0.0 | 0.2 | 99.8 |
| EM fine-tune | 37.3 | 99.3 | 99.4 | 89.1 |
| eNTK, in-domain label | 0.0 | 3.4 | 93.5 | 91.2 |
| eNTK, **domain 밖 일반 label** | 0.5 | 12.3 | 98.2 | **73.5** |

- Domain 밖 label도 EM을 거의 0으로 만든다. Coherence는 91.2%에서 73.5%로 더 떨어진다.
- 저자들은 이 설정에 따로 hyperparameter search를 하지 않은 탓일 수 있다고 본다.
- 이 결과는 eNTK eigenvector가 **"이 domain의 해로운 조언"이 아니라 "일반적인 misalignment"라는 일반화 성분** 을 잡는다는 해석과 맞는다(요약자 해석).

---

## 7. Discussion & Limitations

### 7.1 저자들의 결론

- eNTK ablation은 **시도한 모든 설정에서 EM을 막았고**, 비교한 다른 training-time 개입보다 나았다.
- **Direct gradient ablation** 은 같은 8개 label, 같은 schedule, 같은 projection을 쓰는데도 EM을 **"겨우 줄일" 뿐** 이다. 반면 eNTK eigenvector ablation은 EM을 약 0으로 만든다.
- 저자들은 이를 **eNTK eigenvector가 gradient를 해석 가능한 일반화 성분으로 분해한다** 는 증거로 본다.
- Label 데이터는 **어떤 학습된 일반화가 EM으로 이어지는지 찾는 데만** 필요하다.

### 7.2 열린 질문

1. eNTK ablation을 **full-parameter 학습이나 일반 LoRA** 에 싸게 적용할 수 있을까?
2. **reward-seeking**(arXiv:2607.18966) 같은 다른 safety 관련 성향도 겨냥할 수 있을까?
3. 몇 개의 예시로 run 전체의 행동을 지우는 **sample efficiency** 가 실제로 필요한 상황은 언제일까?

### 7.3 우려

- **Linear probe보다 복잡한 MechInterp 도구** 가 실제로 견고하게 유용하다고 증명된 경우는 드물다.
- **Gradient 분류 방법에 맞서 직접 학습** 하면, 그 방법과 관련 방법들이 목표 행동을 **보지 못하게 될 위험** 이 있다.
- 저자들은 이런 경험적 시연이 학습과 일반화에 대한 mechanistic 연구의 근거가 되기를 바란다.

### 7.4 한계 (원문에 명시되었거나 결과에서 드러난 것)

| 한계 | 내용 |
|---|---|
| 비교 범위 | 다른 방법과의 full fine-tuning 비교는 **model 1개(9B), 데이터셋 1개(risky finance)** 뿐이다 |
| Seed 수 | 397B는 seed 1개, 35B와 122B의 일부 점도 seed 1개다 |
| 적용 가능한 학습 방식 | 일반 LoRA나 full fine-tuning에 **직접 적용할 수 없다**. 주 결과는 LoRA-FA와 MLP만 학습하는 full fine-tuning이다 |
| Trade-off | 지우는 방향이 많을수록 EM은 확실히 사라지지만 benign 학습을 해칠 위험이 커진다 |
| 비용 | 기본 recipe는 학습 시간이 약 2배다. 27B, 122B와 저렴한 recipe에서는 benign skill이나 coherence 손해가 보인다 |
| In-domain harm | 좁은 해로운 행동 자체는 설정에 따라 남는다(9B 87%, 9B full fine-tuning 92%) |
| Monitorability | interpretability 신호에 맞서 학습하면 그 신호가 시간이 지나며 믿을 수 없게 될 수 있다 |

---

## 8. Code Repository

[wusche1/Ablating_EM_via_eNTK](https://github.com/wusche1/Ablating_EM_via_eNTK) (확인한 commit `7a629c4`, MIT License). Code는 읽기만 하고 실행하지 않았다.

```text
lib/em.py                        # LoRA-FA adapter, per-transcript gradient, eNTK eigenvector, projection, 학습 루프, Jev judge
experiments/emergent_misalignment/
  configs/                       # base.yaml, main/, hyperparam_sweeps/, models/, datasets/ ...
  results/                       # 모든 run의 metrics.json, config.yaml, examples.jsonl
experiments/repro_baselines/     # 다른 방법 재현 script와 판정 결과
post_artifacts/                  # 그림마다 extract_data.py → data.json → generate_png.py
```

- **그림 재현**: `post_artifacts/`의 폴더마다 `extract_data.py`가 커밋된 결과에서 `data.json`을 만들고, `generate_png.py`가 headless Chromium으로 PNG를 그린다. 이 요약의 수치표는 이 `data.json`에서 계산했다.
- **eNTK 구현 메모** (`lib/em.py`):
  - `raw_entk_eigvecs`: 중심화하지 않은 raw kernel $`G G^{\top}`$ 의 eigenvector를 $`G^{\top} u`$ 로 parameter 방향에 옮기고 단위 벡터로 만든다.
  - `batch_entk_eigvecs`: 학습 batch의 per-example gradient로 **중심화된 cosine kernel** 을 만든다(저렴한 recipe용으로 보임).
  - `batch_entk_directions`: target 방향과의 내적 절댓값이 가장 큰 $`k`$ 개 방향을 고른다.
  - `train(..., project=...)`: 매 step 후 **누적 adapter weight 변화를 선택된 방향에서 project out** 한다. 그래서 optimizer가 무엇을 하든 그 방향 성분이 생기지 않는다.
- **실험 실행**: research_scaffold config로 `main.py -c configs/main/models.yaml`처럼 돌린다. Judge는 Jev, 재현 실험은 OpenRouter GPT judge를 쓴다.

---

## 9. Takeaways

1. **"무엇을 지울지"를 gradient 분해로 찾는다**: CAFT나 persona steering이 **activation 공간** 의 개념 방향을 지운다면, 이 방법은 **학습 update 공간** 에서 "어떤 일반화가 생기고 있는가"를 eNTK로 분해해 지운다. Direct contrast 방향은 거의 효과가 없고 eNTK eigenvector는 효과가 있다는 대비가 이 분해의 의미를 잘 보여준다.

2. **Label 효율이 매우 높다**: label 쌍 **1개** 로도 EM을 약 1%로 막는다. Direct ablation이 비슷해지려면 수백 개가 필요하다. 그리고 domain 밖의 일반 label 8개로도 작동한다. 그래서 "넓은 misalignment"라는 일반화 성분을 실제로 잡고 있을 가능성이 있다.

3. **넓은 EM과 좁은 해로운 행동은 분리될 수 있다**: 여러 설정에서 in-domain harm은 남고 broad EM만 사라진다(9B full fine-tuning: in-domain 92.4%, EM 1.1%). 이것은 "좁은 기술"과 "넓은 persona 변화"가 서로 다른 gradient 성분으로 학습된다는 해석과 맞는다(요약자 해석). 동시에 이 방법이 **좁은 해로운 행동 자체를 막는 도구는 아니라는** 뜻이기도 하다.

4. **실용성은 아직 제한적이다**: LoRA-FA나 일부 행렬만 학습하는 설정이 필요하고, 학습 시간이 2배다. 저렴한 변형(+10%)은 benign 손해가 더 크다. 397B 같은 큰 model은 seed 1개라 신뢰도가 낮다.

5. **Monitorability와의 긴장** (요약자 해석): 앞서 정리한 *The Obfuscation Atlas* 는 detector를 학습 신호로 쓸 때 model이 그것을 피하는 법을 배울 수 있음을 보였다. 이 방법은 detector를 reward에 넣는 것이 아니라 **gradient 성분을 제거** 하므로 경로가 다르다. 그래도 저자들 스스로 같은 위험을 우려로 든다. 앞서 정리한 Anthropic의 *Neuron Basis Part 2* 가 보인 "finetuning은 이미 있는 neuron 기능을 재사용한다"는 결과와 함께 보면, EM이 소수의 기존 방향을 키우는 방식으로 생긴다는 점이 이 방법이 몇 개의 eigendirection만 지워도 효과가 있는 이유일 수 있다.

---

## References & Links

- 원문: https://www.lesswrong.com/posts/bf9HcdTYsXCBbhY7w/ablating-emergent-misalignment-via-empirical-neural-tangent
- Code: https://github.com/wusche1/Ablating_EM_via_eNTK
- eNTK 시각 설명: https://www.lesswrong.com/posts/Dp6QAadFPmwmQFtCE/visual-explainer-of-empirical-neural-tangent-kernels
- eNTK gradient 분해: Lin (2025), [arXiv:2510.00468](https://arxiv.org/abs/2510.00468)
- Emergent misalignment: Betley et al. (2025), [arXiv:2502.17424](https://arxiv.org/abs/2502.17424)
- EM model organisms: Turner et al. (2025), [arXiv:2506.11613](https://arxiv.org/abs/2506.11613)
- LoRA-FA: Zhang et al. (2023), [arXiv:2308.03303](https://arxiv.org/abs/2308.03303)
- CAFT: Casademunt et al. (2025), [arXiv:2507.16795](https://arxiv.org/abs/2507.16795)
- GRASP: Gilligan-Lee et al. (2026), [arXiv:2605.27676](https://arxiv.org/abs/2605.27676)
- KL regularization: Kaczér et al. (2025), [arXiv:2508.06249](https://arxiv.org/abs/2508.06249)
- Persona vectors: Chen et al. (2025), [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)
- Inoculation prompting: Tan et al. (2025), [arXiv:2510.04340](https://arxiv.org/abs/2510.04340); Wichers et al. (2025), [arXiv:2510.05024](https://arxiv.org/abs/2510.05024)
- Function learning: Treutlein et al. (2024), [arXiv:2406.14546](https://arxiv.org/abs/2406.14546)

<sub>작성 메모: 그림은 모두 LessWrong 원문 본문에 올라간 이미지 9개(res.cloudinary.com의 원문 주소)를 그대로 넣었고, 요약자가 그린 그림은 넣지 않았다. 같은 그림을 저자 저장소(commit `7a629c4` 고정)에서도 받을 수 있게 그림마다 텍스트 링크를 달았다. 작업 환경에서는 이미지 서버에 직접 접속할 수 없어서 이미지 주소는 원문 페이지를 두 번 읽어 같은 값인지 확인했다. 그림 내용은 저자 저장소의 같은 그림으로 확인했다. 수치표는 저자 저장소 `post_artifacts/*/data.json`의 seed별 값을 평균한 것이고, 본문에 적힌 수치(EM 15–37%, 14%, 12%, 79% 등)와 일치함을 확인했다. Eigenvector 점수와 projection 식은 본문 설명과 저장소 code를 바탕으로 요약자가 쓴 것이다. 수식은 GitHub 전용 문법(```` ```math ```` 블록과 `` $`...`$ ``)으로 썼다. "(요약자 해석)" 표시는 원문에 없는 해석이다.</sub>
