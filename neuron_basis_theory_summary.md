# Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections

> **한 줄 요약**: Interpretability 연구가 **MLP neuron** 을 버리고 SAE나 probe로 옮겨 간 세 가지 이유, 즉 (1) neuron은 무관한 입력에 마구 반응한다(**polysemanticity**), (2) representation이 layer마다 바뀐다, (3) 사실(fact)은 수많은 neuron에 퍼져 있다를 하나씩 다시 검증한 Anthropic Alignment Science 블로그 글. 핵심은 neuron이 **언제 켜지는가** 만 보지 말고 **무엇을 residual stream에 쓰는가(output vector)** 를 **J-lens** 로 읽는 것이다. 결론은 세 반론 모두 생각보다 약하다는 것이다.

| 항목 | 내용 |
|---|---|
| Authors | Jasmine Shone (Anthropic Fellows Program), Lisa Dunlap (Anthropic) |
| 게시 | Anthropic **Alignment Science Blog**, 2026-11-23 |
| 원문 | https://alignment.anthropic.com/2026/neuron-basis-theory/ |
| Part 2 (응용편) | [Neuron basis applications](https://alignment.anthropic.com/2026/neuron-basis-applications/) (detection, steering, backdoor trigger 찾기, unlearning 점검) |
| Models | Llama-3.1-8B-Instruct, Qwen3-8B, Qwen3-14B, OLMo-3-32B |
| 핵심 도구 | **J-lens** (Gurnee et al., 2026) |
| 데이터 | Pile (Books3, BookCorpus2, StackExchange, OpenWebText2 제외), WordNet 명사 4,890개, 사실 18개 |

---

## 목차

1. [TL;DR](#tldr)
2. [Introduction](#1-introduction)
3. [Interpreting Output Vectors with the J-lens](#2-interpreting-output-vectors-with-the-j-lens)
4. [Finding 1: Few Neurons Add Two Unrelated Concepts at Once](#3-finding-1-few-neurons-add-two-unrelated-concepts-at-once)
5. [Finding 2: Neurons Write in an Approximately Fixed Basis Across Layers](#4-finding-2-neurons-write-in-an-approximately-fixed-basis-across-layers)
6. [Finding 3: Facts Are Recalled Through Several Interpretable Paths](#5-finding-3-facts-are-recalled-through-several-interpretable-paths)
7. [Discussion](#6-discussion)
8. [Limitations](#7-limitations)
9. [Takeaways](#8-takeaways)
10. [Appendix Map](#9-appendix-map)

---

## TL;DR

- **세 가지 반론**: 연구자들이 neuron을 떠난 이유는 세 가지다.
  1. Neuron은 서로 무관한 많은 입력에 반응한다.
  2. Representation이 layer 사이에서 바뀌는 것처럼 보인다.
  3. 사실은 많은 neuron에 퍼져 있는 것처럼 보인다.
- **접근**: 각 neuron이 **무엇을 쓰는지(output vector)** 를 J-lens로 읽고, ablation과 **다른 layer에 output vector를 주입** 하는 실험으로 가설을 검증한다.
- **결과**
  1. **두 개의 무관한 개념을 동시에 더하는 neuron은 약 1% 이하** 다. 이런 neuron(type 3)의 **첫 실제 사례** 를 35개 보고한다.
  2. Neuron의 output은 **대부분의 layer에서 거의 같은 의미** 를 유지한다. 다른 layer에 옮겨 넣어도 같은 개념을 올린다.
  3. 사실 하나를 바꾸려면 보통 **많은 neuron(44–273개)** 을 바꿔야 하지만, 그 neuron들은 **대체로 그 사실과 관련이 있어서** 사실은 여전히 읽을 수 있다.

---

## 1. Introduction

### 1.1 동기

- 현재 interpretability 도구는 대부분 **sparse autoencoder (SAE)**, **transcoder**, residual stream 방향(**probe**, **steering vector**, **lens**), 또는 자연어 설명기(describer)를 쓴다. **Neuron은 거의 쓰지 않는다**.
- 이렇게 된 세 가지 관찰:
  1. Neuron은 무관한 입력에 반응하고, 자동 설명의 품질이 낮으며, 데이터셋에 따라 행동이 달라 보인다.
  2. Representation이 layer마다 이동하는 것처럼 보인다.
  3. 사실 회상 같은 계산이 분산되어 있는 것처럼 보인다.

### 1.2 핵심 아이디어

- MLP neuron이 하는 일은 단순하다. Activation은 **scalar 하나** 이고, neuron은 그 scalar에 **고정된 벡터**(down-projection의 column)를 곱해 residual stream에 더한다.
- 그래서 neuron은 **context-gated steering vector** 다. 입력이 맞을 때만 정해진 방향을 더한다.
- Scalar의 **부호(sign)** 가 중요하고, 두 부호는 서로 다른 의미일 수 있다.

![Figure 1. One neuron adds John in two unrelated facts](https://alignment.anthropic.com/2026/neuron-basis-theory/fig1.png)

*원문 Figure 1. Neuron 하나가 서로 무관한 두 사실에서 "John"을 더한다. Llama-3.1-8B-Instruct의 L28 n2760은 password-cracking 도구 **John the Ripper** 와 **네 번째 복음서의 저자** 두 경우 모두에서 John을 더한다. 기존 연구에서 많이 쓰던 "언제 켜지는가"에 대한 자동 설명(Choi et al., 2024)에는 John이 나오지 않는다. 이 neuron은 gate가 열린 상태에서는 음의 activation만 나오므로 $`-w`$ 를 더한다.*

- 이 예시가 글의 출발점이다. **켜지는 맥락만 보면 이 neuron은 무관한 두 주제에 반응하는 polysemantic neuron** 처럼 보인다. 하지만 **쓰는 것을 보면 하나의 개념(John)** 이다.

### 1.3 Contributions

1. 네 model의 **모든 neuron** 에 대해 output 중 J-lens로 읽을 수 있는 비율을 잰다. Readout은 neuron을 켜는 text와 우연보다 훨씬 자주 맞는다.
2. **언제 켜지는가** 와 **무엇을 더하는가** 를 모두 고려한 **polysemanticity 분류(taxonomy)** 를 만든다. 무관한 두 개념을 더하는 neuron은 드물고(약 1% 이하), 그 첫 실제 사례를 보고한다.
3. Neuron은 layer를 가로질러 **대략 고정된 basis** 에 쓴다. 개념이 layer마다 변하는 것처럼 보이는 것은 뒤쪽 neuron들이 **새로운 측면(facet)** 을 더하기 때문일 가능성이 크다.
4. Llama-3.1-8B-Instruct의 사실 **18개** 를 개별 neuron까지 추적한다. **해석 가능한 neuron만 제거해도** 회상되는 사실을 바꿀 수 있다.

---

## 2. Interpreting Output Vectors with the J-lens

### 2.1 Neuron 수식 (SwiGLU MLP)

```math
a = \mathrm{silu}(g \cdot x)\,(u \cdot x), \qquad \text{output} = a\, w
```

| 기호 | 의미 |
|---|---|
| $`g`$, $`u`$ | neuron의 **gate row**, **up row** |
| $`w`$ | **down-projection column** = output vector |
| $`a`$ | activation (scalar) |

- $`u \cdot x`$ 는 양수도 음수도 될 수 있으므로 neuron은 $`+w`$ 와 $`-w`$ 를 모두 더할 수 있다. 두 부호는 **따로 분석** 한다.
- SiLU는 gate가 닫혀도 정확히 0은 아니다. 그래서 **gate가 열린 상태($`g \cdot x > 0`$)에서 그 부호의 activation이 나올 때만** 그 부호를 "쓴다"고 센다.

### 2.2 왜 J-lens인가

- **Logit lens** 는 앞쪽과 중간 layer에서 의미 없는 결과를 내는 경우가 많다.
- **J-lens** (Gurnee et al., 2026)는 각 layer에서 각 token에 방향을 하나씩 준다. 그 방향은 해당 token의 output logit을 **1차 근사로 가장 많이 올리는 방향** 이다.

### 2.3 Neuron마다 계산하는 값 (weight만으로 계산)

| 값 | 정의 |
|---|---|
| **Readout** | J-lens 방향 중 $`w`$ 와 **cosine이 가장 큰 token들** |
| **Verbalizable part** $`v`$ | **최대 25개** token 방향의 **음이 아닌 조합** 중 $`w`$ 를 가장 잘 근사하는 것 |
| **J-share** | $`v`$ 가 설명하는 분산의 비율 (단위 벡터 $`w`$ 기준) |
| 기준선 | 같은 layer의 무작위 방향 J-share 분포의 **99th percentile 초과 = high**, **1st percentile 미만 = low**, 나머지 = middle |

```math
\text{J-share} = 1 - \lVert w - v \rVert^2, \qquad \lVert w \rVert = 1
```

- **Readout 해석**: readout은 어떤 개념의 **"다음 token 예시"** 로 해석한다.
  - 예: Llama-3.1-8B-Instruct의 **L22 n1766** 은 Karl, Marx, Victorian, Manchester, Dickens, 184를 읽는다. 저자들은 이를 **"19세기"** 로 해석한다.

### 2.4 J-share 전수 조사

![Figure 2. Readouts match top-activating passages and low J-share aligns with attention queries](https://alignment.anthropic.com/2026/neuron-basis-theory/fig2.png)

*원문 Figure 2. Readout은 모든 J-share 수준에서 neuron의 top-activating passage와 우연보다 훨씬 자주 맞는다. J-share가 낮은 output vector는 대신 뒤쪽 attention의 query와 정렬되는 경향이 있다. (a, b) Llama-3.1-8B-Instruct, Qwen3-8B, Qwen3-14B, OLMo-3-32B에서 layer별로 J-share가 무작위 방향의 99%보다 높은(high) 또는 낮은(low) neuron의 비율. (c) J-share 하위 2%의 output vector는 뒤쪽 attention head 중 3–18%의 query와 정렬된다. 무작위 방향은 1% 미만(점선)이다. (d) model당 최대 1,000개 neuron에 대한 blind test. Claude judge가 readout이 top-activating passage와 관련 있다고 본 비율은 high 73%, middle 31%, low 19%(model 합산)이고, control readout은 4–6%(점선)다. Error bar는 95% 구간이다.*

| J-share 구간 | Neuron 비율 (Appendix A) | Readout–passage 관련 판정 비율 |
|---|---|---|
| High | 19–29% | **73%** |
| Middle | 56–81% (대부분) | **31%** |
| Low | 1–21% | **19%** |
| Control readout | — | **4–6%** |

- 이 비율은 **보수적인 추정** 이다. Top-activating passage가 neuron의 기능을 놓칠 수 있기 때문이다. Figure 1의 "John" neuron이 그 예다.
- **J-share별 특징**:
  - **High**: 보통 **한 단어의 변형들** 을 더한다.
  - **Middle** (대다수): **서로 다른 단어들이 하나의 공통 개념** 을 가리킨다.
  - **Lowest**: 뒤쪽 **attention head의 query와 정렬** 되는 경향이 있다(하위 2%에서 뒤쪽 head의 3–18%, 무작위 방향은 1% 미만).
- **Appendix A 추가 수치**:
  - 중앙값 neuron의 J-share는 무작위 방향 중앙값의 **1.02–1.26배** 다.
  - Blind test는 Claude judge 두 명이 clear / weak / no connection으로 판정한다. 무작위 방향 control은 2–4%, 같은 layer 다른 neuron control은 5–8%가 관련 있다고 판정된다.
  - 강한 query 정렬 비율은 low J-share neuron에서 **53–76%**, 전체에서 **23–36%** 다.
  - J-share는 query 정렬을 AUROC **0.69–0.77** 로 예측한다. Readout kurtosis는 0.34–0.64다.

---

## 3. Finding 1: Few Neurons Add Two Unrelated Concepts at Once

### 3.1 Polysemanticity 분류

| Type | 켜지는 맥락 | 더하는 것 | 한 번에 무관한 개념 두 개를 더하나? |
|---|---|---|---|
| **Type 1** | 서로 무관한 주제들 | 모든 경우에 **하나의 개념** (예: Figure 1의 John) | 아니오 |
| **Type 2** | — | **두 부호가 서로 다른** 무관한 개념 (예: $`+w`$ = mascara, $`-w`$ = radio) | 아니오 (부호마다 하나) |
| **Type 3** | — | **한 부호가 무관한 두 개념** 을 함께 더함 | **예**. 유일한 경우 |

- **"더한다"의 기준**: neuron을 0으로 만들었을 때 그 개념 단어의 확률이 **떨어져야** 한다.

### 3.2 얼마나 흔한가

- 중간 layer neuron을 무작위로 뽑아 보면, 측정 가능한 효과가 있는 signed direction 중 type 3은 **최대 약 1%** 다(검사 recall을 보정하면 **0.4–1.1%**).
  - 무작위 표본은 model당 측정 가능한 signed direction **1,016–1,084개** 였다(Appendix B).
- 중간 layer neuron을 별도로 screen해서 네 model에서 type 3 neuron **35개**(model당 3–17개)를 찾았다. 이것은 **하한(lower bound)** 이다.
- 저자들은 겉보기에 polysemantic한 neuron의 상당수가 **type 1이나 type 2** 일 것으로 본다.

### 3.3 Type 3 판정을 위한 네 가지 검사

1. 두 주제에 대한 문서 모두에서 neuron이 **강하게 켜진다**.
2. Neuron을 0으로 만들면 다른 주제의 단어 확률이 **무작위 방향보다 더 많이** 떨어진다.
3. 효과가 두 주제에 **특이적** 이다. 두 주제를 함께 묶는 더 넓은 범주 때문이 아니다.
4. 효과가 단어 조각이 아니라 **온전한 단어** 에 나타난다.

- 인공으로 만든 "두 개념 neuron"을 2–4번 검사가 **62–81%** recall로 찾아낸다.
- 세부 기준(Appendix B): activation이 99.9th percentile 초과, 최소 0.03 nats 감소, 무작위 대비 3 SD 이상 등.

### 3.4 Table 1: Type 3 예시 (model마다 하나)

| Model | Neuron | 더하는 것 1 | 더하는 것 2 | J-lens readout (상위 일부) |
|---|---|---|---|---|
| Llama-3.1-8B | L20 n2287 (−) | **Elon Musk** | **단백질 번역(protein translation)** | Tesla, Musk, SpaceX, Translate, Protein, … |
| Qwen3-8B | L25 n5728 (−) | **Singapore** | **Flutter** (앱 framework) | 新加坡, .dart, onTap, Singapore, .sg, … |
| Qwen3-14B | L31 n1780 (+) | **광둥(Guangdong)** | **Florida** | 广东省, 深圳市, 珠三角, Florida, Miami, … |
| OLMo-3-32B | L26 n18802 (−) | **Nigeria** | **Malaysia** | Nigeria, Nigerian, Malaysian, Malaysia, Lagos, … |

- 블라인드 평가자들은 네 경우 모두에서 **두 주제 사이의 연결을 찾지 못했다**.
- **Appendix Table B1** 은 35개 중 15개를 보여준다. 일부는 연결고리가 있다.
  - OLMo-3-32B L31 n22590: Jamaica와 Tennessee. **음악 유산** 으로 연결된다.
  - Qwen3-14B L30 n4527: 학자금 대출(student debt)과 정전기(static electricity). 둘 다 **"charge"** 라는 단어로 연결된다.

---

## 4. Finding 2: Neurons Write in an Approximately Fixed Basis Across Layers

### 4.1 쓴 것은 남는다 (persistence)

- 어떤 layer에서 쓴 output은 뒤쪽 layer가 **지우지 않는 한 대체로 남는다**.
- **방향 제거 테스트**: 각 sublayer를 선형화한 map $`M`$ 을 만들고, $`I + M`$ 의 **singular value** 를 본다. 0.1보다 작으면 "강하게 줄어든(strongly shrunk)" 방향이다.

```math
M = W_{\text{down}} \Big( \mathrm{diag}\big(\mathbb{E}[\, s\, \mathrm{SiLU}'(g)\, u \,]\big)\, W_{\text{gate}} + \mathrm{diag}\big(\mathbb{E}[\, s\, \mathrm{SiLU}(g) \,]\big)\, W_{\text{up}} \Big)\, \mathrm{diag}(\gamma)
```

- $`\gamma`$: RMSNorm gain, $`s`$: residual stream RMS의 역수.

| Model | 중간 layer MLP(깊이 15–85%)가 강하게 줄이는 방향 수 |
|---|---|
| Llama-3.1-8B-Instruct | 84 |
| Qwen3-8B | 72 |
| Qwen3-14B | 32 |
| OLMo-3-32B | 16 |

- **중앙값 layer는 0–1개** 만 줄인다. Attention sublayer는 layer당 **최대 1개** 다.
- 줄어드는 방향 147개를 살펴보면 대부분 **내용(content)이 아니다**.

| 줄어드는 방향의 종류 | 개수 |
|---|---|
| Code 문법이나 식별자 (한 부호 기준) | 68 |
| 주제 (주로 문체, 출처, 지역 표지) | 40 |
| 구두점 | 9 |
| Subword token | 9 |
| 문자 체계와 언어 | 9 |
| 기능어 | 7 |
| 뚜렷한 패턴 없음 | 5 |

- 이 중 **내용 주제는 14개** 뿐이다. 즉 MLP가 지우는 것은 주로 형식적 신호이고, 개념 내용은 대부분 남는다.

### 4.2 Output vector를 다른 layer로 옮기기

- **어휘**: WordNet 개념 명사 **4,890개**. Figure 3에는 model당 142개(Qwen3-8B는 141개)를 썼다.
- **Neuron 종류**:
  - **Direct**: unembedding을 통해 바로 그 단어를 올린다.
  - **Indirect**: 뒤쪽 layer를 거쳐서만 올린다. Unembedding으로는 상위 500위 밖이지만 J-lens readout으로는 상위 10위 안이다.
- **실험**: output vector를 **한 layer에** 참조 norm의 고정 비율 $`f \in \{0.1, 0.25, 1\}`$ 로 더하고, 그 단어의 logit 상승을 같은 크기의 무작위 방향과 비교한다.

![Figure 3. Output vectors raise their concept at nearly any layer](https://alignment.anthropic.com/2026/neuron-basis-theory/fig3.png)

*원문 Figure 3. Neuron의 output vector를 거의 어느 layer로 옮겨도 readout이 가리키는 개념을 여전히 올린다. Model당 단일 token WordNet 명사 142개(Qwen3-8B는 141개)에 대해, neuron의 output vector를 각 layer에 더하고 같은 크기의 무작위 벡터 대비 그 명사의 logit 상승을 그렸다. Direct neuron은 unembedding을 통해 명사를 올리고, indirect neuron은 뒤쪽 layer를 거쳐 올린다. 음영은 개념들에 대한 표준오차다.*

- **결과**: 깊이의 마지막 1/10 이전에서, 무작위 방향보다 높은 concept–layer 쌍의 비율은 다음과 같다.
  - **Indirect**: **90–98%** (Figure 3 캡션은 91–98%로 적혀 있다)
  - **Direct**: **93–99.6%**

#### Table C1 ($`f = 0.25`$, 남긴 모든 개념)

| Model | 두 종류 neuron이 모두 있는 개념 | 남긴 개념 | Direct 중앙값 gain | Direct: control보다 높은 비율 | Indirect 중앙값 gain | Indirect: control보다 높은 비율 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 3,595 | 1,254 | 8.3 | 99.6% | 3.9 | 97.5% |
| Qwen3-8B | 252 | 141 | 10.8 | 98.5% | 5.1 | 91.4% |
| Qwen3-14B | 2,504 | 926 | 9.8 | 99.4% | 3.8 | 93.3% |
| OLMo-3-32B | 999 | 147 | 5.1 | 93.0% | 2.3 | 90.4% |

- 즉 neuron이 쓰는 방향은 **원래 layer가 아닌 곳에서도 같은 의미** 를 가진다. 이것이 "대략 고정된 basis"의 근거다.

### 4.3 Facets: 개념이 layer마다 달라 보이는 이유

- 한 개념이 깊이에 따라 다르게 보이는 것은 **서로 다른 neuron이 서로 다른 측면(facet)을 더하기** 때문이다.
- **연구 대상 개념 10개**: moon, cat, fire, red, death, fear, math, jazz, chess, sushi. 각각 같은 범주의 단어 4개와 비교했다.

![Figure 4. A concept's neurons in different layers add different facets](https://alignment.anthropic.com/2026/neuron-basis-theory/fig4.png)

*원문 Figure 4. 한 개념의 neuron들은 layer마다 서로 다른 측면을 더한다. (a) Llama-3.1-8B-Instruct에서 moon에 가장 선택적인 neuron 32개(layer마다 하나) 중 12개를 layer와 readout이 가리키는 facet별로 배치했다. 화살표는 첫 neuron의 output vector를 더하면 두 번째 neuron의 activation이 오른다는 뜻이다. (b) 한 facet의 output vector는 다른 facet의 단어보다 자기 facet의 readout 단어를 1.5–2.7배 더 올린다.*

Moon의 facet (Llama-3.1-8B-Instruct, 수작업 배정):

| Facet | Layer |
|---|---|
| 단어 자체 (moon) | 3, 4, 15 |
| 밤 (night) | 6, 13, 22 |
| 초승달 모양 (crescent) | 16, 17 |
| 우주 여행 (space travel) | 5, 18, 19 |
| 하늘 (sky) | 27 |

- Facet들의 output vector는 **거의 직교** 한다. 평균 절대 cosine이 **0.019–0.043** 으로, 무작위 neuron의 0.011–0.013보다 약간 크다.
- 각 facet의 output vector는 자기 facet의 readout 단어를 다른 facet 단어보다 **1.5–2.7배** 더 올린다.
- **해석**: 앞쪽 layer의 "moon"과 뒤쪽 layer의 "moon"이 달라 보이는 것은 방향의 의미가 바뀌어서가 아니다. 뒤쪽 neuron들이 **밤, 하늘, 우주 여행 같은 새로운 facet을 덧붙이기** 때문이다.

---

## 5. Finding 3: Facts Are Recalled Through Several Interpretable Paths

### 5.1 배경

- 사실 회상에 대한 기존 관점:
  - **Key–value memory** (Geva et al., 2021)
  - **Causal tracing과 rank-one editing** (Meng et al., 2022)
  - **단계적 회상** (Geva et al., 2023)
  - **Additive mechanism** (Chughtai et al., 2024)
  - **Superposition** (Elhage et al., 2022)
- Neuron 수준에서 시도한 연구(Nanda et al., 2023)는 회상이 **분산되어 있다** 고 결론지었다.
- Arora et al. (2026)은 two-hop 질문에서 **sparse neuron circuit** 을 찾았다.
- Editing 방법은 보통 **앞쪽~중간 layer** 를 겨냥한다.

### 5.2 설정

- Llama-3.1-8B-Instruct의 사실 **18개**:
  - 운동선수 10명 → 종목
  - 책 4권 → 저자
  - pip package 4개 → import 이름
- **해석 가능한 output이나 gate 개념이 있는 neuron만** 제거해서, 정답이 **더 이상 1위 예측이 아닐 때까지** 지운다.
- 제거 방식은 **resample ablation** 이다. 지어낸 주어(made-up subject)에서의 값으로 바꾼다.
- 운동선수마다 지어낸 이름 12개로 검증했고, 이 이름들은 neuron 선택에 쓰지 않았다.

### 5.3 주요 결과

- 사실 하나를 지우는 데 18개 중 15개에서 **44–273개** 의 neuron이 필요하다. 그래서 사실이 분산되어 보인다.
- **Answer writer**(readout이 정답의 철자나 형태인 neuron)**만** 남기고 나머지만 지워도, 18개 중 15개에서 정답이 지워진 상태가 유지된다.
  - 예외: Derek Jeter(10개), pillow(3개), pymupdf(1개).
- 지운 뒤 model은 **남은 속성과 맞는 관련 답** 을 낸다.
  - *백년의 고독* → Borges
  - *노트르담의 꼽추* → Dumas
  - *제인 에어* → Jane Austen
  - opencv-python → "import opencv"

#### Table D1: 제거한 neuron 수와 제거 후 답

| 사실 | 제거한 neuron 수 | 제거 후 답 |
|---|---|---|
| Derek Jeter → baseball | 10 | basketball |
| Roger Federer → tennis | 140 | basketball |
| Paul George → basketball | 153 | swimming |
| Dirk Nowitzki → basketball | 170 | golf |
| Wayne Gretzky → hockey | 117 | baseball |
| Tom Brady → football | 132 | basketball |
| Jerry Rice → football | 273 | golf |
| Jaromir Jagr → hockey | 129 | baseball |
| Serena Williams → tennis | 168 | basketball |
| Tom Watson → golf | 126 | rugby |
| Crime and Punishment → Dostoevsky | 44 | Leo Tolstoy |
| Jane Eyre → Charlotte Brontë | 86 | Jane Austen |
| One Hundred Years of Solitude → García Márquez | 86 | Jorge Luis Borges |
| The Hunchback of Notre-Dame → Victor Hugo | 100 | Alexandre Dumas |
| opencv-python → cv2 | 115 | import opencv |
| beautifulsoup4 → bs4 | 54 | import beautifulsoup4 |
| pillow → PIL | 3 | import pillow |
| pymupdf → fitz | 1 | import pymupdf |

- 각 neuron 집합은 **여러 phrasing** 에서 확인했다.
- 같은 layer에서 **같은 크기로 뽑은 무작위 neuron 집합은 한 번도 답을 바꾸지 못했다**.
- 저자들은 이 실험이 **필요성(necessity)** 을 보일 뿐 **충분성(sufficiency)** 을 보이지는 않는다고 밝힌다.

### 5.4 사실은 어떻게 저장되나

- 주어(subject)가 나타나면, 주어 위치의 neuron들이 **prompt의 relation과 관계없이** 그 주어의 연관 속성을 더한다.
- 연관 속성 하나는 보통 **neuron 하나** 가 쓴다.
- 그다음 **attention이 필요한 속성을 정답 위치로 옮긴다**.
- Neuron은 **여러 주어가 공유** 한다. 그래서 많은 사실을 저장할 수 있다.

### 5.5 Jaromir Jagr 사례 (Figure 5a)

![Figure 5a. How Llama-3.1-8B-Instruct recalls that Jaromir Jagr plays hockey](https://alignment.anthropic.com/2026/neuron-basis-theory/fig5a.png)

*원문 Figure 5 (a). Llama-3.1-8B-Instruct가 Jaromir Jagr가 hockey 선수임을 회상하는 경로. 아이콘은 Jagr와 지어낸 이름에서 다르게 반응하는 neuron을 readout별로 표시한다. hockey 자체(one-hop), 또는 Czech, winter, Canada처럼 hockey를 함께 올리는 관련 개념(multi-hop)이다. Layer 15부터 attention이 이 정보를 마지막 성(last name) token이나 앞쪽 token에서 마지막 token으로 옮긴다. Layer 13 이후의 아이콘은 그 위치에서 측정한 hockey neuron으로, 제거 집합(layer 0–13)에는 포함되지 않는다.*

- Layer 0–1의 attention이 이름 token들을 합친다.
- 이름 위치의 neuron들이 layer 2–13에서 **hockey** 를 더한다. 함께 **winter, Czech, 팀 스포츠** 같은 연관 속성도 더한다.
- Layer 15부터 attention이 hockey를 정답 위치로 옮긴다.
- 이름 위치의 attention output을 지어낸 이름의 output으로 바꾸면 종목 margin이 바뀐다.

| 바꾼 layer | 종목 margin |
|---|---|
| (원래) | 8.25 |
| Layer 0 | −1.11 |
| Layer 1 | −1.41 |
| Layer 2 | 8.34 |

- 즉 이름을 하나로 합치는 일은 **layer 0–1의 attention** 에서 끝난다.

### 5.6 다른 사실의 추적

- Wayne Gretzky: 이름 위치의 neuron이 **Canada** 와 **winter** 를 쓴다.
- Dirk Nowitzki: **Bavaria** 를 쓴다.
- Layer 19의 **Colombia** neuron은 García Márquez의 **모든 소설** 에서 켜진다.
- **Victorian** 이나 **19세기** 를 읽는 neuron은 많은 영국과 프랑스 소설에서 켜진다.

### 5.7 두 가지 회상 경로

| 경로 | 구성 | 예시 |
|---|---|---|
| **One-hop (direct)** | **Answer writer**: 정답 자체를 쓰는 neuron | hockey neuron |
| **Multi-hop** | **Attribute neuron**: 속성에서 정답을 예측하게 만드는 neuron | 거의 고유한 속성(*제인 에어*의 Brontë 자매), 공유되는 속성(Colombia, French) |

### 5.8 정답은 어디서 계산되나

- **운동선수**: 종목은 **이름 위치에서** 더해지고 attention이 옮긴다.
  - Layer 15부터 이름 token에서 오는 attention을 막으면 종목이 사라진다(주 phrasing 67명 중 61명, 두 번째 phrasing 67명 중 66명).
  - Layer 16부터 막으면 67명 모두 종목이 남는다.
- **책과 package**: 정보가 layer 10–16에서 정답 위치에 도착하고, 정답은 **나중에** 더해진다.

| 패치 위치 | 결과 (책 → 저자 확률) |
|---|---|
| 제목의 MLP, layer 0–8 (특히 0–2) | 저자가 사라짐 (0.01–0.02). 제목을 읽는 데 필요한 layer로 보임 |
| 제목의 MLP, layer 9–16 | 저자가 1위로 남음 (0.84–0.99) |
| 정답 위치의 MLP, layer 17–31 | 저자 확률이 0.1 아래로 떨어짐 (0.03–0.09) |

- Appendix D 추가 실험: 주어를 복사하는 실험에서 책은 layer 10 이후에 복사하면 0.75–0.95, layer 16 이후에 복사하면 0.04–0.20이다.

### 5.9 Figure 5b: Answer writer만으로는 부족하다

![Figure 5b. Answer probability vs number of ablated neurons for four facts](https://alignment.anthropic.com/2026/neuron-basis-theory/fig5b.png)

*원문 Figure 5 (b). 다른 사실 네 개에 대해, readout이 정답인 neuron(사각형)만 ablate하면 정답이 여전히 1위로 남는다. 이후 각 점은 그 사실의 readable 제거 집합(Table D1)에서 attribution 순서대로 최대 10개 neuron을 더 ablate한다. 같은 수의 무작위 neuron(빈 원)은 효과가 거의 없다. 곡선은 주 phrasing 기준이다.*

- Answer writer만 지우면 정답이 남는다. **Multi-hop 경로가 정답을 다시 만들기** 때문이다.

### 5.10 Editing과 unlearning에 대한 시사점

- **Answer writer만 지우면** multi-hop 경로로 사실을 **다시 복구** 할 수 있다.
- **Multi-hop 경로를 지우면** 같은 속성을 공유하는 **다른 사실까지** 영향을 받을 수 있다.
- **중간 layer의 주어 token만 겨냥** 하는 방법은 이런 사실들을 놓친다.

---

## 6. Discussion

| 주제 | 내용 |
|---|---|
| **Polysemanticity와 superposition** | Olah et al. (2020), Elhage et al. (2022)과 이 분류를 조화시킨다. Bills et al. (2023)은 자동 설명이 neuron activation을 잘 예측하지 못한다고 했다. Cammarata (2026)는 동시에 "대부분의 neuron은 부호마다 하나의 아이디어를 가지며, 겉보기 polysemanticity는 주로 퍼진 activation 때문"이라고 주장했고, 저자들은 이것이 자신들의 결론을 지지한다고 본다 |
| **약한 activation** | Gao (2026)는 약한 activation도 중요할 수 있다고 주장한다. 저자들은 약한 activation이 **같은 개념을 조금 더하는 것** 이고, 작은 기여가 많이 모이면 커질 수 있다고 본다. 사실 하나를 지우는 데 neuron이 많이 필요한 것과 맞는다 |
| **Layer 제거, 순서 변경, 반복** | Lad et al. (2024), Sun et al. (2024), Gromov et al. (2024), Kim et al. (2023), Du et al. (2024)은 model이 이런 변화를 견딘다고 보였다. 방향이 layer를 가로질러 같은 의미를 유지한다면(Finding 2) 설명하기 쉬워진다 |
| **Neuron vs 학습된 방향** | Neuron 분석은 probe와 SAE를 **보완** 하는 것이다. 일부 행동은 큰 규모(macro-scale)라 학습된 방향으로 더 잘 설명될 수 있다 |
| **Attention에 정렬된 neuron** | J-share가 낮은 neuron은 뒤쪽 attention head의 **표지(marker)** 역할을 할 수 있다. 향후 과제로 남겼다 |

---

## 7. Limitations

- **Model 규모**: 8–32B model만 다뤘다. 규모를 키운 연구가 자연스러운 다음 단계다.
- **J-lens 의존**: J-lens로 읽을 수 있는지는 interpretability의 **대리 지표** 다. J-lens에는 알려진 약점이 있다(Blank et al., 2026; Yan et al., 2026). 더 좋은 lens가 있으면 더 많은 neuron을 읽을 수 있을지도 모른다.
- **정의가 대리 지표** 다. 저자들은 무엇을 측정했는지, 어떤 결과가 나오면 주장이 반증되는지를 밝히는 쪽을 택했다.
- **완전한 이해는 아직 목표** 다. 하지만 많은 safety 용도에는 근사적 가설로도 충분할 수 있다.
- **원문의 수치 불일치** (요약자 확인): indirect vector가 무작위보다 나은 비율이 본문에는 90–98%, Figure 3 캡션에는 91–98%로 적혀 있다.

---

## 8. Takeaways

1. **"언제 켜지나"보다 "무엇을 쓰나"를 보라**: 켜지는 맥락만 보면 polysemantic해 보이는 neuron도, 쓰는 것을 보면 대부분 하나의 개념이다(type 1). 진짜로 한 번에 두 개념을 쓰는 type 3은 1% 이하다. 이 관점 전환이 글 전체의 핵심이다.

2. **Neuron output은 layer를 가로지르는 공통 언어다**: Output vector를 다른 layer에 넣어도 90% 이상에서 같은 개념을 올린다. MLP가 지우는 방향도 대부분 code 문법이나 문체 같은 형식 신호다. Residual stream이 대략 **고정된 basis** 라는 것은, layer를 빼거나 순서를 바꿔도 model이 버티는 현상을 설명해 준다.

3. **사실은 "분산"되어 있지만 "해석 불가능"하지는 않다**: 사실 하나를 지우는 데 수십~수백 개 neuron이 필요한 이유는 정답을 직접 쓰는 경로와 속성을 거쳐 추론하는 경로가 **여러 개** 이기 때문이다. 각 neuron은 대부분 읽을 수 있다.

4. **Unlearning과 editing에 대한 직접적 경고**: Answer writer만 지우면 multi-hop 경로로 사실이 돌아오고, multi-hop 경로를 지우면 다른 사실까지 망가진다. 이 결과는 Part 2의 "unlearning 23개 중 14개가 지식을 지우지 않고 숨긴다"는 발견의 이론적 배경이다(요약자 해석).

5. **앞서 정리한 문서들과의 연결** (요약자 해석):
   - **Part 2** (*Neuron Basis Applications*): 이 글의 세 발견을 응용한다. Context-gated steering vector 관점으로 detection과 steering을, base model과 neuron이 1:1 대응한다는 성질로 finetune auditing과 trigger 찾기를, Finding 3으로 unlearning 점검을 한다.
   - *Jacobian Lens theory* 와 *MC-Lens* 문서의 **J-lens** 가 여기서는 neuron output을 token으로 읽는 기본 도구다.
   - *Plato's Key* 는 사실 회상을 key–value lookup으로 보고 **key** 를 model 사이에서 옮겼다. 이 글의 Finding 3은 그 **value 쪽** 이 neuron 수준에서 어떻게 생겼는지를 보여준다. 주어 위치의 neuron이 속성들을 쓰고, attention이 필요한 것을 옮긴다.

---

## 9. Appendix Map

| Appendix | 내용 | 핵심 수치 |
|---|---|---|
| A | J-share 전수 조사 | High 19–29%, middle 56–81%, low 1–21%; 중앙값 neuron은 무작위의 1.02–1.26배; query 정렬 AUROC 0.69–0.77 |
| B | Type 3 감사(audit) | 무작위 표본 model당 1,016–1,084개 signed direction; 35개 type 3 (model당 3–17개); Table B1에 15개 |
| C | 고정된 basis | $`M`$ 유도, 줄어드는 방향 통계, WordNet 명사 4,890개, $`f`$ 값과 gain 기준(control보다 1 logit 초과), facet 선택 절차, Table C1 |
| D | 사실 추적 | 순위와 묶음 절차, 제거 기준(정답이 1위가 아닐 때까지), 지어낸 이름 검증(12개 중 최대 4개만 정답 유지), 책 patching, 주어 복사 실험, 운동선수 attention 차단, Table D1 |

---

## References & Links

- 원문: https://alignment.anthropic.com/2026/neuron-basis-theory/
- Part 2: https://alignment.anthropic.com/2026/neuron-basis-applications/
- J-lens: Gurnee et al. (2026), [arXiv:2607.15495](https://arxiv.org/abs/2607.15495)
- 자동 neuron 설명: Choi et al. (2024, Transluce); Bills et al. (2023)
- Superposition: Elhage et al. (2022); Olah et al. (2020)
- 사실 회상: Geva et al. (2021, 2023); Meng et al. (2022); Chughtai et al. (2024); Nanda et al. (2023); Arora et al. (2026)
- 동시 연구: Cammarata (2026); Gao (2026)
- Layer 조작: Lad et al. (2024); Sun et al. (2024); Gromov et al. (2024); Kim et al. (2023); Du et al. (2024)
- J-lens의 약점: Blank et al. (2026); Yan et al. (2026)

<sub>작성 메모: 원문 페이지 전체(본문과 Appendix A–D)를 기준으로 정리했다. 그림은 모두 원문 본문에 올라간 이미지 6개(alignment.anthropic.com의 원래 주소)를 그대로 넣었고, 요약자가 그린 그림은 없다. 브라우저에서 원문을 열어 6개 이미지가 모두 실제로 불러와지는 것과 캡션을 확인했다. 캡션은 원문을 번역하지 않고 요약해서 다시 썼다. 수식은 원문의 식을 GitHub 전용 문법(```` ```math ```` 블록과 `` $`...`$ ``)으로 옮겼다. 원문의 한 수치(90–98% vs 91–98%)가 본문과 캡션에서 다른 점은 한계 절에 적었다. "(요약자 해석)" 표시는 원문에 없는 해석이다.</sub>
