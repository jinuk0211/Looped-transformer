# Plato's Key

> **한 줄 요약**: 서로 따로 학습된 두 LLM 사이에서, **회전(rotation) 하나와 전역 스케일(global scale) 하나** 를 gradient descent 없이 **닫힌 형태(closed form)** 로 맞추기만 하면, 한 LLM(donor)의 hidden representation을 다른 LLM(recipient)이 **자기 것처럼 써서 사실을 회상(factual recall)** 할 수 있다는 Hazy Research(Stanford) 블로그 글. **Platonic Representation Hypothesis** 를 "비슷하다"가 아니라 **"바꿔 끼울 수 있다(interchangeable)"** 는 기능적 증거로 검증한다.

| 항목 | 내용 |
|---|---|
| Authors | Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré |
| 소속 | Hazy Research, Stanford |
| 게시 | Hazy Research Blog, 2026-11-25 (8분 분량) |
| 원문 | https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key |
| Models | base LLM 12개, 8개 family, 1.5B–27B (Llama 8B, Llama 3B, Mistral 7B, Falcon 7B, Granite 2B, DeepSeek 7B, GLM 9B, Qwen 1.5B, Qwen 7B, Qwen 14B, Gemma 9B, Gemma 27B) |
| 데이터 | 사실 8,800개, relation 16종 (수도, 저자 등), model pair 20개 |
| Code / 데이터 공개 | 글에 링크 없음 |
| 연락처 | vicheng@stanford.edu |

---

## 목차

1. [TL;DR](#tldr)
2. [Hero Image](#0-hero-image)
3. [Motivation: Similar Is Not Interchangeable](#1-motivation-similar-is-not-interchangeable)
4. [Rotations Transfer Factual Representations](#2-rotations-transfer-factual-representations)
5. [Rotations Chain and Work in Lower Dimensions](#3-rotations-chain-and-work-in-lower-dimensions)
6. [Rotations Unlock Dark Memories](#4-rotations-unlock-dark-memories)
7. [Looking Ahead](#5-looking-ahead)
8. [Limitations](#6-limitations)
9. [Takeaways](#7-takeaways)

> **그림에 대해**: 이 글의 본문 그림 Figure 1–6은 이미지 파일이 아니라 페이지 안에 **코드(inline SVG)로 직접 그려져** 있다. 그래서 GitHub Markdown에 이미지로 넣을 수 있는 주소가 없다. 아래에는 본문에 실제 이미지 파일로 올라간 **hero image만** 넣었다. Figure 1–6은 원문 링크를 달고, 그림 안의 글자와 수치를 그대로 옮겨 표로 정리했다.

---

## TL;DR

- **질문**: 한 LLM이 **gradient descent 없이** 다른 LLM의 representation을 자기 것 대신 쓸 수 있을까?
- **방법**: 사실 회상을 **key–value lookup** 으로 본다. Donor의 **key**(주어 마지막 token의 hidden state)를 **회전 + 전역 스케일** 로 recipient 공간에 옮겨, recipient의 key 자리에 끼워 넣는다(swap). 맵은 두 model이 모두 아는 사실 **5,000개 미만** 으로 닫힌 형태로 맞춘다.
- **결과 세 가지**
  1. **Transfer**: 회전한 donor key로 recipient가 donor의 답을 내는 비율이 중앙값 **41%** 다. 자기 key를 바꿔 끼운 **self-swap은 55%** 다. Ridge regression이나 MLP 같은 더 유연한 맵은 거의 더 낫지 않다.
  2. **Chaining과 compression**: 회전을 이어 붙인 A → B → C는 직접 A → C 정확도의 중앙값 **99%** 를 유지한다. Model마다 **principal component 256개** 만 써도 full rotation 정확도의 중앙값 **74%** 가 남는다.
  3. **Dark memories**: recipient가 weight에 저장했지만 스스로는 떠올리지 못하는 사실 중 **18%** 를, 회전한 donor key가 되살린다.
- **추가 발견**: PRH에서 쓰는 기하학적 유사도 지표(**mKNN**)로 layer를 고르면 transfer 정확도가 중앙값 **4.5%** 로, transfer 기준으로 고른 layer의 약 1/10이다. **기하학적으로 비슷해도 기능적으로 바꿔 끼울 수 있는 것은 아니다**.

---

## 0. Hero Image

![Plato hands a glowing golden key along a beam of light to a small robot holding a cabinet of books](https://hazyresearch.stanford.edu/static/posts/2026-11-25-platos-key/hero.png)

*원문 hero image. 플라톤이 빛줄기를 따라 빛나는 황금 열쇠를 책장을 든 작은 로봇에게 건네는 그림이다. 제목의 "key"는 사실 회상에서의 **key**(질의 representation)와 Platonic Representation Hypothesis를 함께 가리킨다(요약자 해석).*

---

## 1. Motivation: Similar Is Not Interchangeable

- **Platonic Representation Hypothesis (PRH)** (Huh et al., 2024, [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)): 따로 학습된 network들이 **공유된 representation으로 수렴** 한다는 가설이다.
- 기존 연구는 representation 사이의 **기하학적 유사성(geometric similarity)** 을 보였다(예: Kornblith et al., 2019, [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)).
- 저자들의 주장: **유사성은 상호교환성(interchangeability)이 아니다**. 두 공간이 비슷해 보여도, 한 model이 다른 model의 representation을 **실제로 쓸 수 있는지** 는 별개의 문제다.
- **핵심 질문**: "한 LLM이 gradient descent 없이 다른 LLM의 representation을 자기 것 대신 쓸 수 있는가?"
- **예시**: recipient에게 "The capital of Germany is"를 주면 "Berlin"이라고 답한다. 여기에 donor의 "France" hidden state를 끼워 넣으면 답이 **"Paris"** 로 바뀐다.

---

## 2. Rotations Transfer Factual Representations

### 2.1 사실 회상 = key–value lookup

- 사실 회상을 **key–value lookup** 으로 본다.
  - **앞~중간 layer**: 주어의 **마지막 token** 위치에 **key** 를 만든다(Geva et al., 2020, [arXiv:2012.14913](https://arxiv.org/abs/2012.14913); Meng et al., 2022, [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)).
  - **뒤쪽 layer**: weight에서 **value** 를 꺼낸다(Geva et al., 2023, [arXiv:2304.14767](https://arxiv.org/abs/2304.14767)).
- 저자들은 **value가 아니라 key를 바꿔 끼운다**. 바꿔 끼운 결과 답이 바뀌면, 그 representation이 **전달(transfer)된 것** 이다.

### 2.2 Figure 1: Transferring a representation between LLMs

> 🔗 **[Figure 1 원문에서 보기](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)** (페이지 안에 코드로 그려진 그림이라 이미지로 넣지 못함)

*원문 캡션: hidden state **하나** 를 바꿔 끼운다. Token은 왼쪽에서 오른쪽, layer는 아래에서 위로 진행한다.*

그림 내용 (그림 안의 글자 기준):

| 단계 | 내용 |
|---|---|
| **Extract** | DONOR LLM에 "The capital of France is"를 넣고, layer $`\ell_A`$ 에서 "France" 위치의 hidden state를 꺼낸다 |
| **Map** | ROTATE + SCALE로 donor 공간에서 recipient 공간으로 옮긴다 |
| **Swap** | RECIPIENT LLM의 "The capital of Germany is"에서 layer $`\ell_B`$ 의 "Germany" hidden state 자리에 넣는다 |
| 결과 | 원래 답 "Berlin" 대신 **"Paris" ✓** |

### 2.3 Procrustes 맵

Donor A와 recipient B의 평균 key를 $`\mu_A, \mu_B`$, **중심화한 key 행렬**(한 열이 key 하나)을 $`\tilde{Z}_A, \tilde{Z}_B`$ 라고 하자. 맵은 다음과 같다.

```math
\hat{z}_B = \mu_B + s\, R\, (z_A - \mu_A)
```

```math
\tilde{Z}_B \tilde{Z}_A^{\top} = U \Sigma V^{\top}, \qquad
R = U V^{\top}, \qquad
s = \frac{\lVert \tilde{Z}_B \rVert_F}{\lVert \tilde{Z}_A \rVert_F}
```

- $`R`$ 은 thin SVD로 구한 **orthogonal Procrustes** 회전이다. 즉 다음 문제의 해다(요약자 보충).

```math
R = \arg\min_{R^{\top} R = I} \big\lVert R \tilde{Z}_A - \tilde{Z}_B \big\rVert_F
```

- $`s`$ 는 recipient의 **전체 퍼짐(overall spread)에 대략 맞추는** 전역 스케일 하나다.
- 여기서 "회전"은 **반사(reflection)** 와, hidden 차원이 다른 model 사이의 **semi-orthogonal 맵** 까지 포함한다.
- 두 LLM이 모두 회상하는 학습 사실 **5,000개 미만** 으로 **닫힌 형태** 로 맞춘다. Gradient descent가 전혀 필요 없다.

### 2.4 실험 설정

| 항목 | 내용 |
|---|---|
| Model | base LLM 12개, 8개 family, 1.5B–27B |
| Model pair | 20개 |
| 사실 | 8,800개, relation 16종 (수도, 저자 등) |
| 사실 필터 | 두 LLM이 **각자 스스로 회상하는** 사실만 사용 |
| 분할 | **주어(subject) 단위** 로 train / validation / test |
| Layer 선택 | donor의 $`\ell_A`$ 와 recipient의 $`\ell_B`$ 를 validation에서 고름 |
| **Transfer accuracy** | swap 후 recipient가 **donor의 답** 을 생성하는 비율 |
| **Self-swap** (기준선) | recipient 자기의 "France" key를 자기의 "Germany" key 자리에 $`\ell_B`$ 에서 끼워 넣음 |

- **Self-swap이 100%가 아닌 이유**: 정보가 다른 token과 다른 layer에도 남아 있어서, key 하나만 바꿔도 답이 항상 뒤집히지는 않는다. 그래서 self-swap이 사실상의 **상한선** 역할을 한다.

### 2.5 결과

> 🔗 **[Figure 2 원문에서 보기](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)** (페이지 안에 코드로 그려진 그림이라 이미지로 넣지 못함)

*원문 캡션: 20개 model pair의 transfer accuracy. (a) 점 하나가 model pair 하나이고 선은 중앙값이다. Control에는 무작위 회전과 섞은(shuffled) 회전이 있다. (b) 각 맵이 우리 회전보다 유의하게 낫거나 나쁜 model pair 수 (Holm 보정 p < 0.05).*

#### (a) 회전한 key는 41%

| 조건 | Transfer accuracy (test 사실) |
|---|---|
| Own key (self-swap) | 중앙값 **55%** |
| **Rotated donor key** | 중앙값 **41%** (범위 34–46%) |
| Controls (무작위·섞은 회전 등) | pair별 최고 control도 **최대 2.2%** (0.6–2.2%) |

- 회전은 self-swap 정확도의 중앙값 **73%** 를 유지한다(범위 60–93%).
- **Family를 넘는 pair** 가 오히려 조금 더 잘 유지된다: cross-family **75%**, 같은 family 안 **69%**.

Pair별 예시 (본문 Fig. 2a 기준):

| Donor → Recipient | Rotated key |
|---|---|
| Llama-3.1-8B → Mistral-7B | 34% |
| Llama-3.1-8B → Qwen2.5-7B | 35% |
| Gemma-2-27B → Llama-3.1-8B | 35% |
| Llama-3.1-8B → Gemma-2-9B | 40% |
| Llama-3.1-8B → Llama-3.2-3B | 43% |
| GLM-4-9B → Llama-3.1-8B | 46% |

| Donor → Recipient | Self-swap |
|---|---|
| Qwen2.5-1.5B → Qwen2.5-7B | 65% |
| Qwen2.5-7B → Qwen2.5-14B | 65% |
| Llama-3.1-8B → Mistral-7B | 44% |

#### (b) 다른 맵은 회전을 거의 이기지 못한다

20개 pair 중 회전보다 유의하게 **낫거나 / 차이 없거나 / 나쁜** pair 수 (그림 안의 수치):

| 맵 | Better | Not significant | Worse |
|---|---|---|---|
| Ridge regression, rescaled | 4 | 13 | 3 |
| Whitened rotation ([vecmap](https://github.com/artetxem/vecmap)) | 2 | 13 | 5 |
| Trained MLP ([arXiv:2503.04429](https://arxiv.org/abs/2503.04429)) | 1 | 8 | 11 |
| Ridge regression ([arXiv:1309.4168](https://arxiv.org/abs/1309.4168)) | 1 | 8 | 11 |
| Least-squares scale | 0 | 7 | 13 |
| Wasserstein Procrustes ([arXiv:1805.11222](https://arxiv.org/abs/1805.11222)) | 0 | 4 | 16 |

- 유연한 맵이 회전을 유의하게 이기는 경우는 전체 비교의 약 **7%** 뿐이다(120번 중 8번, 요약자 확인).
- **Recipient의 스케일을 유지하는 것이 중요하다**. 재스케일 없는 ridge는 11개 pair에서 더 나쁘고, 재스케일한 ridge는 3개에서만 더 나쁘다.
- **Least-squares scale** 은 한 번도 유의하게 낫지 않다.
- **Wasserstein Procrustes** 는 짝지어진 사실 없이 맞추는 방법이다. 16개 pair에서 더 나쁘지만, 회전 정확도의 중앙값 **87%** 를 낸다. 즉 **짝 데이터 없이도 상당 부분 맞출 수 있다**.

### 2.6 기하학적 유사도로 고른 layer는 실패한다

- PRH가 쓰는 **mutual nearest-neighbor similarity (mKNN)** 로 layer를 고르면 transfer accuracy 중앙값이 **4.5%** 다. Transfer 기준으로 고른 layer의 약 **1/10** 이다.
- mKNN은 보통 recipient 깊이의 **처음 5% 안** 에서 최고가 된다. Transfer accuracy는 깊이의 **22–38%** 에서 최고가 된다.
- **결론**: "representation은 기하학적으로 비슷하면서도 **기능적으로 바꿔 끼울 수 없을** 수 있다."

---

## 3. Rotations Chain and Work in Lower Dimensions

### 3.1 질문

- 모든 LLM이 **하나의 공통 기하(geometry)** 를 공유한다면, A → B → C를 이어 붙인 맵도 직접 A → C만큼 잘 전달해야 한다.
- 또 공통 구조가 **저차원** 이라면, 각 model의 상위 principal component만으로도 충분해야 한다.

> 🔗 **[Figure 3 원문에서 보기](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)** (페이지 안에 코드로 그려진 그림이라 이미지로 넣지 못함)

*원문 캡션: 회전 이어 붙이기와 representation 압축. 원판 하나가 LLM 하나의 representation 공간이다.*

그림 내용 (그림 안의 글자 기준):

| 패널 | 내용 |
|---|---|
| **Chaining** | GEMMA(model A) → $`R_1`$ → LLAMA(model B) → $`R_2`$ → QWEN(model C). 세 공간 모두에 "France"가 있고, chained ≈ direct (중앙값 99%) |
| **Compression** | LLM마다 유지하는 component 수(16, 64, 256, all)에 따라, 256개에서 transfer의 74%가 남음 |
| **Shared space?** | 공통된 저차원 구조가 있는가? |

### 3.2 Chaining

- (A → B)와 (B → C) 맵을 **합성** 한다. 직접 맵(A → C)을 쓰지 않고 B를 돌리지도 않는다.
- 같은 끝점 layer에서, 세 LLM이 모두 회상하는 test 사실로 chain과 direct를 비교한다.

> 🔗 **[Figure 4 원문에서 보기](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)** (페이지 안에 코드로 그려진 그림이라 이미지로 넣지 못함)

*원문 캡션: 이어 붙인 회전과 압축한 회전의 transfer accuracy. (a) 점 하나가 chain 하나이고, 띠는 direct 정확도의 95% 이상 구간이다. (b) full rotation 대비 정확도 (model pair 20개의 중앙값과 IQR).*

**(a) Chaining은 direct 정확도의 99%를 유지한다**

- Chain **47개** 중 **40개** 가 direct 정확도의 **95% 이상** 을 유지한다. **92% 아래로 떨어진 chain은 없다**.
- 유지율 중앙값 **99%**. 100%를 넘는 chain도 여럿 있다.

| Chain (A → B → C) | Chain 정확도 | Direct (A → C) | 유지율 |
|---|---|---|---|
| Gemma-2-9B → Llama-3.1-8B → Qwen2.5-7B | 44.5% | 44.7% | 99.4% |
| Qwen2.5-14B → Llama-3.1-8B → Falcon3-7B | 43.5% | 43.5% | 100.0% |
| Gemma-2-27B → Llama-3.1-8B → Qwen2.5-7B | 34.4% | 36.6% | 94.1% |
| Qwen2.5-14B → Qwen2.5-1.5B → Qwen2.5-7B | 43.1% | 46.6% | 92.5% |

- 마지막 예시는 **가장 작은 model(1.5B)을 거쳐도** 92.5%를 유지한다.

**(b) 256개 component로 transfer의 74%를 유지한다**

- 각 LLM의 representation(원래 폭 **1,536–5,120** 차원)을 상위 **principal component** 로 줄인다. Recipient의 나머지 component는 학습 평균값으로 둔다.

| Model당 component 수 | Full rotation 대비 정확도 (중앙값) | IQR |
|---|---|---|
| 16 | 4% | 3–4% |
| 32 | 13% | 11–16% |
| 64 | 35% | 30–38% |
| 128 | 57% | 52–62% |
| **256** | **74%** | 70–81% |
| 512 | 87% | 80–89% |
| 1,024 | 90% | 87–94% |

- **256개를 넘으면 이득이 줄어든다**.
- **시사점**: 각 LLM은 공통된 **저차원 공간으로 가는 회전 하나** 만 있으면 될지도 모른다(Figure 6).

---

## 4. Rotations Unlock Dark Memories

### 4.1 개념

- 선행 연구([arXiv:2503.15299](https://arxiv.org/abs/2503.15299))는 LLM이 **저장은 했지만 회상하지 못하는** 사실이 있음을 보였다. 저자들은 이를 **dark memories** 라고 부른다.
- 질문: 회전한 donor key가 recipient의 dark memory를 **열 수(unlock)** 있을까?

> 🔗 **[Figure 5 원문에서 보기](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)** (페이지 안에 코드로 그려진 그림이라 이미지로 넣지 못함)

*원문 캡션: dark memory 열기. 자기 key로는 recipient가 틀린 답("Denis Villeneuve")을 낸다. Donor의 회전한 key로는 맞는 답("Christopher Nolan")을 회상한다.*

그림 내용 (그림 안의 글자 기준):

| 요소 | 내용 |
|---|---|
| 질의 | "Interstellar"의 감독 |
| Recipient weight 속 기억 (look up in weights) | Dune → Denis Villeneuve, Titanic → James Cameron, Barbie → Greta Gerwig, **Interstellar → Christopher Nolan (dark memory)** |
| Own key로 read out | **Denis Villeneuve** (오답) |
| Donor's key (rotate + scale, $`sR`$) 로 read out | **Christopher Nolan** (정답) |

- 즉 recipient는 정답을 weight에 **갖고 있지만**, 자기 key가 그 기억을 제대로 가리키지 못해 다른 감독을 꺼낸다(요약자 해석).

### 4.2 Dark memory의 정의

- 20개 pair에서 **miss 2,600개** 를 모았다. Donor는 직접 prompt로 회상하지만 recipient는 회상하지 못하는 사실이다.
- Recipient가 다음 검사 중 **하나라도 통과** 하면 그 miss를 dark memory로 센다.
  1. **In-context 예시 3개** 를 주면 맞힌다.
  2. **바꿔 쓴(paraphrased) prompt** 로 물으면 맞힌다.
  3. 같은 relation의 답 **최대 50개** 중에서 정답을 **1위** 로 매긴다.
- 결과: miss의 **56%(1,463개)** 가 dark memory다.

### 4.3 결과

| 항목 | 값 |
|---|---|
| Dark memory 수 | 1,463 |
| 회전한 donor key로 회복 | **267개 (18%)** |
| 최고 control | **최대 1.1%** |

- **해석**: 사실 회상은 weight에 **지식이 없어서** 가 아니라 **representation(key)이 효과적이지 않아서** 실패할 수 있다.

---

## 5. Looking Ahead

> 🔗 **[Figure 6 원문에서 보기](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)** (페이지 안에 코드로 그려진 그림이라 이미지로 넣지 못함)

*원문 캡션: 12개 LLM을 하나의 representation 공간에 정렬할 수 있을까? 단계는 "Twelve views", "Align", "Shared space?"다.*

그림 내용: 12개 model(LLAMA 8B, LLAMA 3B, MISTRAL 7B, FALCON 7B, GRANITE 2B, DEEPSEEK 7B, GLM 9B, QWEN 1.5B, QWEN 7B, QWEN 14B, GEMMA 9B, GEMMA 27B)의 "France"가 각자 다른 좌표계에 있고, 정렬하면 하나의 공통 좌표계(COORDINATE SYSTEM)에 모일 수 있는지를 묻는다.

- 저자들은 이 결과를 **PRH의 기능적 증거** 로 읽는다. Representation은 **"부분적으로 바꿔 끼울 수 있다"**.
- 연구실의 관점인 **"MLP는 Hebbian memory다"**([Hazy Research 블로그, 2026-07-22](https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians))와 연결한다. 한 LLM의 회전한 key로 다른 LLM의 **memory를 질의** 할 수 있다는 것이다.

### 앞으로의 방향

| 방향 | 내용 |
|---|---|
| **공통 기하 이해** | 보편적 representation 공간, multi-hop reasoning, post-trained model, 더 큰 model, 다른 modality |
| **효율적인 시스템** | 재학습 없이 지식 옮기기, 더 싼 inference를 위해 hidden state 재사용, LLM끼리 latent로 직접 통신하기("Neuralese") |

---

## 6. Limitations

원문에는 별도의 한계 절이 없다. 앞으로의 방향과 결과에서 드러나는 한계를 정리하면 다음과 같다.

- **과제 범위**: 단일 hop **사실 회상** 만 시험했다. Multi-hop reasoning은 다루지 않았다.
- **Model 범위**: **base model** 만, **최대 27B** 다. Post-trained model과 더 큰 model은 다루지 않았다.
- **절대 수준**: 회전 transfer(41%)는 self-swap(55%)보다 꽤 낮다. Self-swap 자체도 key 하나만 바꾸는 개입의 한계 때문에 55%에 그친다.
- **Dark memory 판정**: 특정한 검사 세 가지에 의존한다.
- **사실 필터**: transfer 실험은 두 model이 **모두 아는** 사실만 쓴다. 한쪽만 아는 지식을 옮기는 것은 dark memory 실험(회복률 18%)으로만 다룬다.
- **공개 자료**: code, 데이터, model 공개 링크가 없다.

---

## 7. Takeaways

1. **가장 단순한 맵이 거의 최선이다**: 회전 하나와 스케일 하나가 ridge, whitening, MLP보다 거의 항상 같거나 낫다. 두 LLM의 key 공간이 **거의 등거리(isometric)** 관계라는 뜻이다. 유연한 맵이 이기지 못한다는 점은 오히려 **공통 구조가 강하다** 는 증거로 읽을 수 있다(요약자 해석).

2. **"비슷하다"와 "쓸 수 있다"는 다르다**: PRH 문헌의 mKNN은 처음 5% layer를 고르고 거기서는 transfer가 4.5%뿐이다. Representation 수렴을 주장하려면 **기능적 개입(swap)으로 검증** 해야 한다는 방법론적 교훈이다.

3. **공통 공간은 저차원이고 합성 가능하다**: chain이 99%를 유지하고 256차원으로 74%가 남는다. 12개 model이 각자 **회전 하나로 공통 공간에 들어갈 수 있다** 는 가설을 뒷받침한다. 실현되면 N개 model 사이에 N² 개가 아니라 N개의 맵만 있으면 된다.

4. **"모른다"와 "못 꺼낸다"는 다르다**: Dark memory의 18%가 다른 model의 key로 열린다. 회상 실패의 일부는 **지식 부재가 아니라 질의(key) 실패** 다.

5. **앞서 정리한 문서들과의 연결** (요약자 해석):
   - Anthropic의 *Neuron Basis Part 2* 는 unlearning된 model이 지식을 **지우지 않고 숨긴다**(cloze scoring으로 여전히 정답이 1위)는 것을 보였다. 이 글의 "dark memory를 다른 model의 key로 연다"는 방법은 **unlearning이 정말 지웠는지 점검하는 도구** 로 쓸 수 있을 것이다. 원래 model의 key를 회전해 unlearned model에 넣었을 때 답이 나온다면, 지식은 weight에 남아 있는 것이다.
   - *LLMs Memorize Their Own Hallucinations* 와 함께 보면, 사실 회상은 key와 value 양쪽에서 실패할 수 있다. 거짓 value를 저장하는 실패와 맞는 value를 못 가리키는 실패다. 이 글은 후자를 다룬다.
   - *Neuron Basis Part 2* 가 J-lens로 neuron output을 token에 대응시켰듯, 이 글은 **model과 model** 을 회전으로 대응시킨다. 둘 다 "representation 공간 사이에 단순한 선형 대응이 있다"는 같은 방향의 증거다.

---

## References & Links

- 원문: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Platonic Representation Hypothesis: [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)
- Representation similarity: [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
- 사실 회상의 key: [arXiv:2012.14913](https://arxiv.org/abs/2012.14913), [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
- 사실 회상의 value: [arXiv:2304.14767](https://arxiv.org/abs/2304.14767)
- Orthogonal Procrustes: https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem
- Ridge regression 맵: [arXiv:1309.4168](https://arxiv.org/abs/1309.4168)
- Whitened rotation: https://github.com/artetxem/vecmap
- Trained MLP 맵: [arXiv:2503.04429](https://arxiv.org/abs/2503.04429)
- Wasserstein Procrustes: [arXiv:1805.11222](https://arxiv.org/abs/1805.11222)
- Dark memories 선행 연구: [arXiv:2503.15299](https://arxiv.org/abs/2503.15299)
- MLPs as Hebbian memories: https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians

<sub>작성 메모: 원문 페이지를 직접 열어 그림이 어떻게 들어가 있는지 확인했다. 본문에 실제 이미지 파일로 올라간 것은 hero image 하나뿐이고, Figure 1–6은 페이지 안에 inline SVG(코드)로 그려져 있어 GitHub Markdown에서 이미지로 표시할 주소가 없다. 그래서 hero image만 원래 주소로 넣었고, 요약자가 그린 그림은 넣지 않았다. Figure 1–6은 원문 링크를 달고, 그림 안의 글자와 수치를 그대로 옮겨 표로 정리했다. 스케일 $`s`$ 의 분자와 분모는 원문 페이지의 수식 렌더링을 직접 확인했다(분자가 recipient). Orthogonal Procrustes의 최소화 식과 "120번 중 8번" 계산은 요약자가 보충한 것이다. 수식은 GitHub 전용 문법(```` ```math ```` 블록과 `` $`...`$ ``)으로 썼다. "(요약자 해석)" 표시는 원문에 없는 해석이다.</sub>
