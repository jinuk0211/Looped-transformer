# Plato's Key: 회전 하나로 LLM끼리 representation을 바꿔 끼우기
모든 LLM은 언어를 통해 표현된 우리가 살아가는 하나의 공유되는 세상을 표현하는 어떤 representation으로 수렴한다
==========

> **한 줄 요약**: 따로 학습된 두 LLM이 있을 때, **회전(rotation) 하나와 전역 스케일(global scale) 하나** 를 gradient descent 없이 **닫힌 형태(closed form)** 로 구한다. 이것만으로 한 LLM(**donor**)의 hidden state를 다른 LLM(**recipient**)이 **자기 것처럼 써서 사실을 회상(factual recall)** 할 수 있다. Stanford Hazy Research 블로그 글이다. **Platonic Representation Hypothesis (PRH)** 를 "두 representation이 비슷하다"는 수준이 아니라 **"실제로 바꿔 끼울 수 있다(interchangeable)"** 는 기능적 증거로 검증한다.

| 항목 | 내용 |
|---|---|
| 제목 | Plato's Key |
| Authors | Vivien Cheng, Jerry Liu, Morris Yau, Chris Ré |
| 소속 | Hazy Research, Stanford |
| 게시 | Hazy Research Blog, 2026-11-25 (원문 표기 8 min read) |
| 원문 | https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key |
| Models | base LLM 12개, 8개 family, 1.5B–27B: Llama 8B, Llama 3B, Mistral 7B, Falcon 7B, Granite 2B, DeepSeek 7B, GLM 9B, Qwen 1.5B, Qwen 7B, Qwen 14B, Gemma 9B, Gemma 27B |
| 데이터 | 사실(fact) 8,800개, relation 16종(수도, 저자 등), model pair 20개 |
| 핵심 수치 | transfer 41% (self-swap 55%), chaining 99% 유지, 256 PC로 74% 유지, dark memory 18% 회복 |
| Code / 데이터 | 글에 공개 링크 없음 |
| 연락처 | vicheng@stanford.edu |

> **그림에 대해 (꼭 읽어 주세요)**
>
> - 원문의 Figure 1–6은 이미지 파일이 아니다. 페이지 안에 **코드(inline SVG)로 그려져** 있고, Figure 1·3·5·6은 3단계로 바뀌는 **애니메이션** 이다. 그래서 링크로 걸 수 있는 이미지 주소가 없다.
> - 대신 원문 페이지를 직접 열어 **각 그림과 애니메이션의 모든 단계를 화면 그대로 캡처** 했다. 총 14장이고, 요약자가 새로 그린 그림은 없다.
> - 캡처 파일은 `platos_key_figures/` 폴더에 있다. GitHub에서 그림이 보이려면 **이 md 파일과 같은 위치에 `platos_key_figures/` 폴더를 함께 올려야** 한다.
> - 움직이는 원본은 [원문 페이지](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)에서 볼 수 있다.

---

## 목차

1. [TL;DR](#tldr)
2. [Hero Image](#0-hero-image)
3. [배경: Platonic Representation Hypothesis](#1-배경-platonic-representation-hypothesis)
4. [무대: 사실 회상은 key–value lookup](#2-무대-사실-회상은-keyvalue-lookup)
5. [방법: 회전 + 전역 스케일](#3-방법-회전--전역-스케일)
6. [실험 설정](#4-실험-설정)
7. [결과 1: 회전으로 사실 representation이 전달된다](#5-결과-1-회전으로-사실-representation이-전달된다)
8. [결과 2: 회전은 이어 붙여지고 저차원에서도 작동한다](#6-결과-2-회전은-이어-붙여지고-저차원에서도-작동한다)
9. [결과 3: 회전으로 dark memory를 연다](#7-결과-3-회전으로-dark-memory를-연다)
10. [Looking Ahead](#8-looking-ahead)
11. [Limitations](#9-limitations)
12. [Takeaways](#10-takeaways)
13. [용어 정리](#용어-정리)
14. [References & Links](#references--links)

---

## TL;DR

- **질문**: 한 LLM이 **gradient descent 없이** 다른 LLM의 representation을 자기 것 대신 쓸 수 있을까?
- **방법**
  - Factual recall을 **key–value lookup** 으로 본다. 앞~중간 layer가 주어의 마지막 token 위치에 **key** 를 만들고, 뒤쪽 layer가 그 key로 weight에서 **value**(답)를 꺼낸다.
  - Donor의 key(예: "France" 위치의 hidden state)를 **회전 + 전역 스케일** 로 recipient의 좌표계로 옮긴다. 그리고 recipient의 key 자리(예: "Germany" 위치)에 **딱 하나만** 바꿔 끼운다(swap).
  - 맵은 **orthogonal Procrustes** 다. 두 model이 모두 아는 학습 사실 **5,000개 미만** 으로, SVD 한 번이면 닫힌 형태로 구해진다.
- **결과 1, Transfer**
  - 회전한 donor key를 넣으면 recipient가 **donor의 답** 을 내는 비율(**transfer accuracy**)이 중앙값 **41%** (범위 34–46%)다.
  - 자기 "France" key를 넣는 **self-swap** 은 **55%** 다. 회전은 self-swap 정확도의 중앙값 **73%** 를 유지한다.
  - Ridge regression, whitening, trained MLP 같은 더 유연한 맵은 회전을 **거의 이기지 못한다**.
- **결과 2, Chaining과 Compression**
  - 회전을 이어 붙인 A → B → C는 직접 회전 A → C 정확도의 중앙값 **99%** 를 유지한다.
  - Model마다 **principal component 256개** 만 써도 full rotation 정확도의 중앙값 **74%** 가 남는다.
- **결과 3, Dark memories**
  - Recipient가 weight에 저장했지만 스스로는 떠올리지 못하는 사실(**dark memory**) 중 **18%** 를, 회전한 donor key가 되살린다.
  - 회상 실패의 일부는 **지식이 없어서가 아니라 key가 나빠서** 생긴다는 뜻이다.
- **방법론적 경고**: PRH 논문의 기하학적 유사도 지표 **mKNN** 으로 layer를 고르면 transfer가 **4.5%** 에 그친다. Transfer 기준으로 고른 layer의 약 1/10이다. **기하학적으로 비슷하다고 해서 기능적으로 바꿔 끼울 수 있는 것은 아니다**.

---

## 0. Hero Image

![Plato hands a glowing golden key along a beam of light to a small robot holding a cabinet of books](https://hazyresearch.stanford.edu/static/posts/2026-11-25-platos-key/hero.png)

*원문 hero image. 플라톤이 빛줄기를 따라 빛나는 황금 열쇠를 책장을 든 작은 로봇에게 건넨다. 제목의 "key"는 두 가지를 겹쳐 가리키는 것으로 보인다.*

- Factual recall에서 질의 역할을 하는 **key** representation이다. 로봇이 든 책장은 weight에 저장된 기억(value)이다.
- **Plato** 는 PRH의 이름이 온 플라톤의 "동굴의 비유"다. 여러 model은 하나의 실재(이데아)를 서로 다른 각도에서 본 그림자라는 뜻이다.

---

## 1. 배경: Platonic Representation Hypothesis

### 1.1 PRH란

- **Platonic Representation Hypothesis (PRH)** (Huh et al., 2024, [arXiv:2405.07987](https://arxiv.org/abs/2405.07987))는 "neural network들은 **현실에 대한 공유된 representation** 으로 수렴한다"는 가설이다.
- 근거는 서로 다른 데이터, 구조, modality로 학습한 model들의 representation이 점점 **비슷한 기하(geometry)** 를 갖는다는 관찰이다. 예를 들어 두 model에서 "France"와 "Germany"의 거리, "France"와 "Paris"의 거리 같은 **상대적 배치** 가 비슷하다.
- 비유하자면 같은 지도를 서로 다른 방향으로 돌려 놓고, 서로 다른 축척으로 그린 상황이다. 지도 자체(도시들 사이의 관계)는 같고 **좌표계만 다르다**.

### 1.2 "비슷하다"를 재는 방법: CKA와 mKNN

기존 연구는 주로 두 representation 공간의 **유사도 점수** 를 쟀다.

- **CKA** (Centered Kernel Alignment, Kornblith et al., 2019, [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)): 두 공간의 Gram 행렬이 얼마나 닮았는지 잰다.
- **mKNN** (mutual k-nearest-neighbor alignment): PRH 논문의 주 지표다. 같은 입력 $`i`$ 에 대해 model A 공간의 k-최근접 이웃 집합 $`\mathcal{N}_k^A(i)`$ 와 model B 공간의 k-최근접 이웃 집합 $`\mathcal{N}_k^B(i)`$ 가 얼마나 겹치는지를 평균한다(정의는 요약자 보충).

```math
\mathrm{mKNN}(A, B) = \frac{1}{n} \sum_{i=1}^{n} \frac{\left\lvert \mathcal{N}_k^A(i) \cap \mathcal{N}_k^B(i) \right\rvert}{k}
```

- 이런 점수는 **이웃 관계가 비슷한지** 만 본다. 한 model이 상대 model의 벡터를 **넣었을 때 실제로 쓸 수 있는지** 는 알려 주지 않는다.

### 1.3 이 글의 질문: "비슷한가"가 아니라 "바꿔 끼울 수 있는가"

- 저자들의 문제 제기는 **"similar does not mean interchangeable"** 이다.
- 그래서 직접 시험한다. **한 LLM이 gradient descent 없이, 다른 LLM의 representation을 자기 것 대신 쓸 수 있는가?**
- 답: **된다**. 게다가 필요한 맵은 놀랄 만큼 단순하다. **회전 하나와 전역 스케일 하나** 다.
- 대표 예시
  - Recipient에게 "The capital of **Germany** is"를 주면 "**Berlin**"이라고 답한다.
  - Donor의 "**France**" 위치 hidden state를 꺼내 회전·스케일한 뒤, recipient의 "Germany" 위치 hidden state 자리에 넣는다.
  - Recipient의 답이 "**Paris**"로 바뀐다.

---

## 2. 무대: 사실 회상은 key–value lookup

### 2.1 Key와 value

실험 무대는 **사실 회상(factual recall)** 이다. Mechanistic interpretability 연구들은 사실 회상을 대략 다음 두 단계의 **key–value lookup** 으로 설명한다.

| 단계 | 위치 | 하는 일 | 관련 연구 |
|---|---|---|---|
| **Key 만들기** | 앞~중간 layer, **주어의 마지막 token** ("France") | 주어에 대한 정보를 모아 질의 벡터(key)를 만든다. 주로 MLP가 주어 representation을 풍부하게 만든다(subject enrichment) | Geva et al., 2020 [arXiv:2012.14913](https://arxiv.org/abs/2012.14913); Meng et al., 2022 (ROME) [arXiv:2202.05262](https://arxiv.org/abs/2202.05262) |
| **Value 꺼내기** | 뒤쪽 layer, 마지막 token ("is") | 마지막 token이 attention으로 주어 위치의 key를 읽고, 그에 맞는 속성(value, "Paris")을 weight에서 꺼낸다 | Geva et al., 2023 [arXiv:2304.14767](https://arxiv.org/abs/2304.14767) |

- 즉 "France" 위치의 hidden state는 "프랑스에 대해 아는 것을 찾아 줘"라는 **질의** 다. 정답 "Paris"는 그 질의로 **weight(MLP 기억)** 에서 꺼내진다.
- 이 구도 때문에 제목이 **"Plato's Key"** 다. 서로 다른 model의 key가 **같은 실재의 다른 좌표 표현** 이라면, 좌표만 바꿔 주면 상대 model의 기억을 열 수 있어야 한다.

### 2.2 왜 value가 아니라 key를 바꾸나

- 저자들은 **value가 아니라 key를 swap** 한다. 그리고 답을 꺼내는 일은 **recipient의 뒤쪽 layer와 weight에 그대로 맡긴다**.
- 그래서 이 시험은 꽤 엄격하다(요약자 해석).
  - Donor는 "Paris"라는 답을 직접 넘겨주지 않는다. "France라는 질의"만 넘긴다.
  - Recipient는 그 질의를 **자기 기억 체계로 해석** 해서 자기 weight에서 "Paris"를 찾아야 한다.
  - 그러므로 답이 "Paris"로 바뀐다면, donor의 key가 recipient에게 **"France"로 읽혔다** 는 뜻이다.
- 개입 크기도 최소다. **hidden state 단 하나**(한 token, 한 layer)만 바꾼다.

### 2.3 Figure 1: 한 LLM의 hidden state를 다른 LLM에 이식하기

*원문 캡션: Transferring a representation between LLMs. Hidden state **하나** 를 바꿔 끼운다. Token은 왼쪽에서 오른쪽, layer는 아래에서 위로 진행한다.*

원문 그림은 3단계(Extract → Map → Swap) 애니메이션이다. 각 단계를 순서대로 싣는다.

#### Figure 1 (1/3) Extract

![Figure 1 step 1 Extract: take the donor's hidden state at France](platos_key_figures/fig1_1_extract.png)

*Extract. Donor의 "France" 위치 hidden state를 꺼낸다.*

- **왼쪽 격자(DONOR LLM)**: 열은 token("The capital of France is")이고, 행은 layer(아래가 입력에 가까운 쪽)다.
  - 분홍색 칸은 donor가 layer $`\ell_A`$ 까지 계산한 부분이다.
  - **진한 빨간 칸** 이 꺼낼 hidden state다. 위치는 "France" 열, layer $`\ell_A`$ 행이다.
  - "France" 열의 아래쪽 칸이 더 진한 것은, 이 key가 아래 layer에서 "France" token 정보를 모아 만들어졌다는 표시다.
- **가운데 원(ROTATE + SCALE)**: donor 공간의 점들(빨간 점)이 아직 **기울어진 축** 위에 흩어져 있다. 아직 recipient 좌표계와 맞지 않은 상태다.
- **오른쪽 격자(RECIPIENT LLM)**: "The capital of Germany is"를 처리할 준비가 된 recipient다. 아직 아무 계산도 표시되지 않았다.

#### Figure 1 (2/3) Map

![Figure 1 step 2 Map: rotate and scale the state into the recipient's representation space](platos_key_figures/fig1_2_map.png)

*Map. 그 state를 회전하고 스케일해 recipient의 representation 공간으로 옮긴다.*

- 가운데 원의 축이 **똑바로 회전** 되었다. 빨간 점(donor, 회전 후)이 파란 테두리 원(recipient)과 **겹친다**.
- 회전 하나로 donor의 점 구름 전체가 recipient의 점 구름에 포개진다는 것을 보여 준다.
- "**France**"(donor에서 옮겨 온 점, 빨강)와 "**Germany**"(recipient의 원래 점, 파랑)가 따로 표시되어 있다. 이제 recipient 좌표계 안에서 "France" 자리를 가리키는 벡터가 생겼다.

#### Figure 1 (3/3) Swap

![Figure 1 step 3 Swap: replace the recipient's state at Germany; the recipient now answers Paris instead of Berlin](platos_key_figures/fig1_3_swap.png)

*Swap. Recipient의 "Germany" 위치 state를 바꿔 넣는다. 이제 recipient는 "Berlin" 대신 "Paris"라고 답한다.*

- **오른쪽 격자**: recipient가 계산을 진행했다(파란 칸).
  - "Germany" 열의 layer $`\ell_B`$ 칸이 **진한 빨강** 으로 바뀌었다. Donor에서 옮겨 온 key가 들어간 자리다.
  - 그 위쪽 layer와 오른쪽 "is" 열의 위쪽 칸이 **분홍빛** 으로 물든다. 이식된 정보가 recipient의 뒤쪽 계산을 따라 **위로, 그리고 마지막 token으로** 흘러간다는 뜻이다.
  - $`\ell_B`$ 아래의 "Germany" 칸은 여전히 파랑이다. 그 아래 layer에는 recipient 자신의 "Germany" 정보가 남아 있다.
- **출력**: 오른쪽 위에 "~~Berlin~~" → "**Paris ✓**"가 표시된다.
- 요약자 메모: $`\ell_B`$ 아래 layer와 다른 token에는 "Germany" 정보가 남는다. 그래서 같은 model 안에서 바꿔 끼워도(self-swap) 답이 항상 뒤집히지는 않는다. 이것이 뒤에 나오는 self-swap 55%의 이유다.

---

## 3. 방법: 회전 + 전역 스케일

### 3.1 수식

기호는 다음과 같다.

- 학습 사실들에 대해 모은 donor key들의 평균을 $`\mu_A`$, recipient key들의 평균을 $`\mu_B`$ 라 한다.
- 평균을 뺀(centered) key 행렬을 $`\tilde{Z}_A, \tilde{Z}_B`$ 라 한다. 열 하나가 사실 하나의 key다.

맵은 다음과 같다(원문 수식).

```math
\hat{z}_B = \mu_B + s\,R\,(z_A - \mu_A)
```

```math
\tilde{Z}_B \tilde{Z}_A^{\top} = U \Sigma V^{\top}, \qquad R = U V^{\top}, \qquad s = \frac{\lVert \tilde{Z}_B \rVert_F}{\lVert \tilde{Z}_A \rVert_F}
```

- $`R`$ 은 thin SVD로 구한 **orthogonal Procrustes** 회전이다.
- $`s`$ 는 recipient의 **전체 퍼짐(overall spread)** 에 대략 맞추는 **전역 스케일 하나** 다. 차원별 스케일이 아니라 숫자 하나다.
- 원문은 여기서 "rotation"에 **반사(reflection)** 와, hidden 차원이 다른 model 사이의 **semi-orthogonal map** 까지 포함한다고 밝힌다.

$`R`$ 은 아래 최소화 문제의 해다(요약자 보충, 표준 Procrustes 결과).

```math
R = \arg\min_{R^{\top} R = I} \left\lVert R\,\tilde{Z}_A - \tilde{Z}_B \right\rVert_F
```

### 3.2 계산 절차 (요약자 정리)

1. **사실 모으기**: 두 model이 **모두 스스로 회상하는** 학습 사실을 5,000개 미만 고른다.
2. **Key 모으기**: 각 사실의 prompt를 두 model에 넣는다. Donor는 layer $`\ell_A`$, recipient는 layer $`\ell_B`$ 에서 **주어 마지막 token** 의 hidden state를 모은다.
   - 결과는 $`Z_A \in \mathbb{R}^{d_A \times N}`$, $`Z_B \in \mathbb{R}^{d_B \times N}`$ 이다($`N`$ = 사실 수).
3. **중심화**: 각 행렬에서 평균 key $`\mu_A, \mu_B`$ 를 뺀다.
4. **교차 공분산(cross-covariance)**: $`M = \tilde{Z}_B \tilde{Z}_A^{\top} \in \mathbb{R}^{d_B \times d_A}`$ 를 계산한다.
5. **SVD**: $`M = U\Sigma V^{\top}`$ 로 분해하고 $`R = UV^{\top}`$ 로 둔다. $`\Sigma`$ 는 버린다.
6. **스케일**: $`s`$ 를 두 행렬의 Frobenius norm 비율로 둔다.
7. **적용**: 새 사실의 donor key $`z_A`$ 를 $`\hat{z}_B = \mu_B + sR(z_A - \mu_A)`$ 로 옮긴다. 그리고 recipient의 forward pass 중 layer $`\ell_B`$, 주어 마지막 token 위치의 hidden state를 $`\hat{z}_B`$ 로 **덮어쓴다**.

- 학습은 없다. Gradient descent, 반복 최적화, hyperparameter가 없다. **SVD 한 번** 이다.
- Model weight도 건드리지 않는다. Donor와 recipient 모두 **frozen** 이다.

### 3.3 왜 하필 "회전"인가 (요약자 해석)

- 회전(orthogonal map)은 **거리와 각도를 보존** 한다. $`\lVert Rx - Ry \rVert = \lVert x - y \rVert`$ 이고, 내적도 그대로다.
- 그래서 회전으로 옮기면 donor key들 사이의 **상대적 배치(geometry)는 그대로** 두고 **좌표축만 바꾼다**.
- 이 맵이 잘 된다면 두 model의 key 공간이 **같은 모양을 다른 각도에서 본 것** (+ 크기 차이)이라는 뜻이다. PRH가 말하는 "공유된 representation"을 가장 직접적으로 표현한 형태다.
- 반대로 ridge regression이나 MLP처럼 유연한 맵은 공간을 **늘이고 휘게** 할 수 있다. 이런 맵이 잘 된다면 "두 공간 사이에 어떤 복잡한 대응이 있다"는 약한 주장만 할 수 있다. 회전이 거의 최선이라는 결과(5.4절)가 더 강한 주장이 되는 이유다.

### 3.4 차원이 다른 model 사이: semi-orthogonal map (요약자 보충)

Model마다 hidden 폭이 1,536–5,120으로 다르다. 그래서 $`R`$ 은 정사각 회전 행렬이 아니라 $`d_B \times d_A`$ 행렬이다. 그래도 thin SVD에서 $`R = UV^{\top}`$ 는 다음 성질을 가진다.

| 경우 | 성질 | 의미 |
|---|---|---|
| $`d_B \ge d_A`$ (작은 → 큰 model) | $`R^{\top} R = I_{d_A}`$ | donor 공간을 recipient 공간 안에 **거리 보존 그대로 끼워 넣는다**(isometric embedding) |
| $`d_B < d_A`$ (큰 → 작은 model) | $`R R^{\top} = I_{d_B}`$ | donor 공간의 일부 방향을 **버리고**, 남은 부분을 회전한다 |

원문이 말하는 "semi-orthogonal maps between different hidden dimensions"가 이것이다.

### 3.5 스케일 $`s`$: 왜 Frobenius norm 비율인가

- 원문은 $`s`$ 를 "recipient의 overall spread에 대략 맞추는" 값으로 골랐다. 그리고 결과에서 **least-squares로 구한 스케일이 recipient의 스케일을 과소추정한다** 고 보고한다(5.4절).
- 이 차이는 수식으로 바로 보인다(요약자 유도). 회전 $`R`$ 을 고정하고 스케일만 least-squares로 맞추면 다음과 같다. $`R`$ 이 거리를 보존하는 경우를 가정한다.

```math
s_{\mathrm{LS}} = \arg\min_{s} \left\lVert s R \tilde{Z}_A - \tilde{Z}_B \right\rVert_F^2 = \frac{\langle R\tilde{Z}_A, \tilde{Z}_B \rangle_F}{\lVert \tilde{Z}_A \rVert_F^2} = \frac{\mathrm{tr}(\Sigma)}{\lVert \tilde{Z}_A \rVert_F^2}
```

- Cauchy–Schwarz 부등식에 의해 $`\langle R\tilde{Z}_A, \tilde{Z}_B \rangle_F \le \lVert \tilde{Z}_A \rVert_F \lVert \tilde{Z}_B \rVert_F`$ 이므로 다음이 성립한다.

```math
s_{\mathrm{LS}} \le \frac{\lVert \tilde{Z}_B \rVert_F}{\lVert \tilde{Z}_A \rVert_F} = s
```

- 즉 두 공간이 **완벽하게 포개지지 않는 한** least-squares 스케일은 항상 더 작다. 정렬 오차가 있으면 least-squares는 예측을 **평균 쪽으로 줄이는(shrink)** 것이 오차를 줄이는 길이기 때문이다.
- 그런데 recipient의 뒤쪽 layer는 **평소 크기의 key** 를 기대한다. 크기가 작은 key를 넣으면, 이식된 정보가 그 위 layer들이 residual stream에 더하는 값들에 묻혀 약해질 수 있다(요약자 해석).
- 같은 이유로 ridge regression도 출력을 줄인다. 그래서 ridge는 **다시 스케일(rescale)해야 경쟁력이 생긴다**(5.4절).

### 3.6 데이터 양과 rank (요약자 보충)

- 학습 사실은 5,000개 미만이다. Hidden 폭은 최대 5,120이다. 그러므로 $`M = \tilde{Z}_B \tilde{Z}_A^{\top}`$ 의 rank는 사실 수보다 작다.
- 따라서 $`R`$ 은 **데이터가 실제로 차지하는 부분공간** 에서만 의미 있게 정해진다.
- 그래도 test 사실에서 잘 작동한다는 것은, 사실 key들이 원래 **비교적 낮은 차원의 부분공간** 에 놓여 있음을 시사한다. 이는 6.5절의 compression 결과(256차원으로 74%)와도 맞는다.

---

## 4. 실험 설정

### 4.1 Model과 데이터

| 항목 | 내용 |
|---|---|
| Model | base LLM **12개**, **8개 family**, 1.5B–27B (Figure 6에 이름이 나온다) |
| Model pair | **20개**. Family를 넘는 pair와 같은 family 안의 pair가 모두 있다 |
| 사실 | **8,800개**. 각각 "주어 + 답"이며 relation **16종**(수도, 저자 등) 중 하나에 속한다 |
| 사실 필터 | 각 pair마다 **두 LLM이 각자 스스로 회상하는** 사실만 쓴다 |
| 맵 학습량 | 두 model이 모두 아는 학습 사실 **5,000개 미만** |
| Hidden 폭 | 1,536–5,120 |

### 4.2 Transfer accuracy와 self-swap

- **Transfer accuracy**: swap한 뒤 recipient가 **donor의 답**("Paris")을 생성하는 비율이다. 단위는 test 사실이다.
- **Self-swap** (기준선)
  - Model 하나 안에서 한다. Recipient의 "Germany" key 자리에, layer $`\ell_B`$ 에서 **자기 자신의 "France" key** 를 넣는다.
  - Cross-model 맵이 전혀 필요 없으므로 "key 하나만 바꾸는 개입"으로 얻을 수 있는 수준의 **기준(reference)** 이 된다.
  - 100%가 아닌 이유: "Germany" 정보가 **다른 token과 다른 layer에 남아** 있다. 그래서 key 하나만 바꿔도 답이 항상 뒤집히지는 않는다.
- **Controls**: 무작위 회전(random rotation), 그리고 짝을 섞은 데이터로 맞춘 회전(shuffled rotation)이다. 이 control들은 "아무 회전이나 넣어도, 또는 평균·스케일만 맞춰도 답이 바뀌는 것 아닌가?"라는 반론을 막는다.

### 4.3 데이터 분할과 layer 선택

- **주어(subject) 단위로** train / validation / test를 나눈다. 같은 주어(예: France)가 train과 test에 동시에 나오지 않게 해서, 맵이 주어별 key를 **외우는 것** 을 막는다(요약자 해석).
- **Train**: 맵($`\mu_A, \mu_B, R, s`$)을 맞춘다.
- **Validation**: swap할 layer 쌍(donor의 $`\ell_A`$, recipient의 $`\ell_B`$)을 고른다. 기준은 **validation transfer accuracy를 최대화** 하는 쌍이다.
- **Test**: 모든 결과는 test 사실에서 보고한다.

---

## 5. 결과 1: 회전으로 사실 representation이 전달된다

### 5.1 Figure 2

![Figure 2: (a) rotated keys achieve 41% transfer accuracy vs 55% for self-swap; (b) other maps rarely beat the rotation](platos_key_figures/fig2.png)

*원문 캡션: 20개 model pair의 transfer accuracy. (a) 점 하나가 model pair 하나이고, 선은 중앙값이다. Control에는 무작위 회전과 섞은(shuffled) 회전이 있다. (b) 각 맵이 우리 회전보다 **유의하게** 낫거나 나쁜 model pair 수다(Holm 보정 p < 0.05).*

그림 읽는 법:

- **(a) 왼쪽 패널**
  - 회색 빈 원은 pair별 **self-swap** 정확도다. 대략 44–65%에 퍼져 있고 중앙값은 **55%** 다.
  - 빨간 점은 pair별 **회전한 donor key** 정확도다. 대략 34–46%에 모여 있고 중앙값은 **41%** 다.
  - 맨 아래 회색 점이 **control** 이다. 가장 높은 것도 **2.2%** 다.
- **(b) 오른쪽 패널**: 다른 맵 6가지를 같은 swap layer에서 시험했다. 20개 pair 각각에서 회전과 통계 검정을 했다.
  - 파랑은 회전보다 유의하게 **좋음**, 회색은 **유의차 없음**, 빨강은 유의하게 **나쁨** 이다.

### 5.2 (a) 회전한 key는 41%

| 조건 | Transfer accuracy (test 사실, 20 pair) |
|---|---|
| Own key (**self-swap**) | 중앙값 **55%** |
| **Rotated donor key** | 중앙값 **41%** (범위 34–46%) |
| Controls (무작위·섞은 회전) | pair별 최고 control도 **최대 2.2%** (0.6–2.2%) |

- 회전은 self-swap 정확도의 중앙값 **73%** 를 유지한다(범위 60–93%).
  - 즉 "다른 model의 key"가 "자기 key"의 약 3/4만큼 효과가 있다.
- **Cross-family와 within-family의 유지율이 비슷하다**. Cross-family pair는 75%, 같은 family 안의 pair는 69%다.
  - 요약자 메모: 같은 family(같은 tokenizer, 비슷한 데이터)라서 더 잘 맞는 것이 아니다. Gemma ↔ Llama처럼 **전혀 다른 회사의 model 사이** 에서도 똑같이 된다는 점이 PRH 쪽 증거로서 중요하다.
- Control이 거의 0%라는 것도 중요하다. 평균을 recipient의 것으로 바꾸고 크기를 맞춰 넣기만 해서는 답이 바뀌지 않는다. **정확한 방향(회전)** 이 정보를 실어 나른다.

### 5.3 Pair별 수치 (원문 Fig. 2a 데이터)

회전한 donor key:

| Donor → Recipient | Rotated key |
|---|---|
| Llama-3.1-8B → Mistral-7B | 34% (최저) |
| Llama-3.1-8B → Qwen2.5-7B | 35% |
| Gemma-2-27B → Llama-3.1-8B | 35% |
| Llama-3.1-8B → Gemma-2-9B | 40% |
| Llama-3.1-8B → Llama-3.2-3B | 43% |
| GLM-4-9B → Llama-3.1-8B | 46% (최고) |

Self-swap:

| Donor → Recipient | Self-swap |
|---|---|
| Qwen2.5-1.5B → Qwen2.5-7B | 65% |
| Qwen2.5-7B → Qwen2.5-14B | 65% |
| Llama-3.1-8B → Mistral-7B | 44% |

- Self-swap은 recipient 혼자 하는 것이다. 다만 pair마다 쓰는 사실 집합(두 model이 모두 아는 사실)과 layer가 다르므로, 원문은 pair 단위로 표시한다.
- 요약자 메모: Llama-3.1-8B → Mistral-7B는 회전(34%)과 self-swap(44%)이 둘 다 가장 낮은 쪽이다. 그러므로 회전 자체가 나빴다기보다 **이 recipient에서 key 하나 swap의 효과가 원래 작은** 경우로 보인다.

### 5.4 (b) 다른 맵은 회전을 거의 이기지 못한다

비교한 맵(맵 설명은 요약자 보충):

| 맵 | 설명 | 학습 방식 | Better | Not sig. | Worse |
|---|---|---|---|---|---|
| **Ridge regression, rescaled** | 아래 ridge의 출력을 recipient 스케일로 다시 키움 | 닫힌 형태 | **4** | 13 | 3 |
| **Whitened rotation** ([vecmap](https://github.com/artetxem/vecmap)) | 각 공간을 whitening(공분산을 단위행렬로)한 뒤 회전 | 닫힌 형태 | 2 | 13 | 5 |
| **Trained MLP** ([arXiv:2503.04429](https://arxiv.org/abs/2503.04429)) | 비선형 맵 | gradient descent | 1 | 8 | 11 |
| **Ridge regression** ([arXiv:1309.4168](https://arxiv.org/abs/1309.4168)) | 임의의 선형 맵 $`W`$ 를 L2 penalty와 함께 맞춤 | 닫힌 형태 | 1 | 8 | 11 |
| **Least-squares scale** | 회전은 같고, $`s`$ 만 least-squares로 맞춤 | 닫힌 형태 | 0 | 7 | 13 |
| **Wasserstein Procrustes** ([arXiv:1805.11222](https://arxiv.org/abs/1805.11222)) | **짝지은 사실 없이** optimal transport와 Procrustes를 번갈아 맞춤 | 반복 최적화 | 0 | 4 | 16 |

원문이 뽑은 메시지 세 가지:

1. **더 유연한 맵이 거의 이기지 못한다**
   - 같은 swap layer에서 rescale 없는 ridge, whitened rotation, trained MLP가 회전을 유의하게 이긴 경우는 비교의 **7%** 뿐이다. 요약자 확인: 세 맵 × 20 pair = 60번 중 1 + 2 + 1 = 4번, 즉 6.7%다.
   - 파라미터가 훨씬 많은 MLP는 11개 pair에서 오히려 **유의하게 나쁘다**.
2. **Recipient의 평소 스케일을 지키는 것이 중요하다**
   - Rescale 없는 ridge는 11개 pair에서 나쁘다. Rescale한 ridge는 3개 pair에서만 나쁘고 4개에서는 오히려 낫다. 스케일만 고쳤는데 경쟁력이 생긴다.
   - **Least-squares scale은 한 번도 유의하게 낫지 않다**(13개 pair에서 나쁨).
   - 원문 해석은 두 가지다. 첫째, recipient의 평소 스케일을 지키는 것이 중요하다. 둘째, least-squares 적합은 그 스케일을 **과소추정** 한다. 3.5절의 부등식 $`s_{\mathrm{LS}} \le s`$ 가 바로 그 이유다.
3. **짝지은 데이터가 없어도 상당 부분 된다**
   - Wasserstein Procrustes는 "어떤 donor key가 어떤 recipient key와 같은 사실인지"를 모른 채 맞춘다. 그래도 회전 정확도의 중앙값 **87%** 를 낸다.
   - 요약자 해석: 두 공간의 **점 구름 모양 자체** 가 비슷해서, 모양만 맞춰도 대응이 상당 부분 복원된다는 뜻이다. PRH에 대한 꽤 강한 증거다.

### 5.5 기하학적 유사도(mKNN)로 고른 layer는 실패한다

이 절은 "**geometric similarity does not guarantee functional transfer**"를 직접 보인다.

- 실험: swap layer를 transfer accuracy 대신 PRH 논문의 주 지표인 **mKNN** 으로 고른다. 같은 validation set을 쓴다.
- 결과

| Layer 선택 기준 | Test transfer accuracy (중앙값) | 최고가 되는 recipient 깊이 |
|---|---|---|
| Validation **transfer accuracy** | 약 41% | 깊이의 **22–38%** |
| **mKNN** (기하학적 유사도) | **4.5%** (약 1/10) | 보통 깊이의 **처음 5% 안** |

- mKNN은 아주 앞쪽 layer를 고른다. 그런데 그 layer의 representation을 옮겨 넣으면 답이 거의 바뀌지 않는다.
- 요약자 해석
  - 맨 앞 layer는 아직 **token embedding** 에 가깝다. "France" token은 어느 model에서나 "France" token이므로 이웃 관계가 비슷해 mKNN이 높게 나온다.
  - 하지만 그 위치에서는 사실 회상용 key가 **아직 만들어지지 않았다**. 그리고 앞쪽 layer에서 바꿔 넣으면 그 위 layer들이 다른 token의 "Germany" 정보로 덮어쓸 여지도 크다.
  - Transfer가 가장 잘 되는 깊이 22–38%는 ROME 등이 말한 **앞~중간 layer MLP에서 주어 key가 만들어지는 구간** 과 맞는다.
- 원문 결론: representation은 **기하학적으로 비슷하면서도 기능적으로는 바꿔 끼울 수 없을** 수 있다. 그런데도 간단한 **좌표 변환** 하나로 한 LLM이 다른 LLM의 representation을 쓸 수 있다.

---

## 6. 결과 2: 회전은 이어 붙여지고 저차원에서도 작동한다

### 6.0 질문

- 회전은 **model pair** 마다 맞춘다. 그렇다면 **모든 LLM이 하나의 기하를 공유** 하는 걸까?
  - 그렇다면 회전을 이어 붙인 A → B → C가 직접 회전 A → C만큼 잘 돼야 한다(**chaining**).
- 또 사실을 전달하는 데 **몇 차원이 필요할까**(**compression**)?

### 6.1 Figure 3: Chaining, Compression, Shared space?

*원문 캡션: 회전 이어 붙이기(chaining)와 representation 압축(compression). 원판 하나가 LLM 하나의 representation 공간이다.*

#### Figure 3 (1/3) Chaining

![Figure 3 step 1 Chaining: Gemma (A) to Llama (B) to Qwen (C) via R1 and R2; chained is approximately direct, median 99%](platos_key_figures/fig3_1_chaining.png)

*Chaining. 회전을 이어 붙인 A → B → C는 직접 회전 A → C transfer accuracy의 중앙값 99%를 유지한다.*

- 세 원판은 GEMMA(model A, 빨강), LLAMA(model B, 회색), QWEN(model C, 파랑)이다.
- 각 원판 안에는 같은 사실들의 key가 **같은 모양의 다각형** 으로 그려져 있다. 다만 **돌아간 방향이 다르다**. "France" 점의 위치가 원판마다 다르다.
- 위쪽 화살표 $`R_1`$, $`R_2`$ 는 A → B, B → C 회전이다. 아래쪽 점선 "direct"는 A → C를 직접 맞춘 회전이다.
- 오른쪽 QWEN 원판에서 빨간 선(A를 두 번 회전해 옮긴 것)이 파란 원(C의 원래 key)에 **그대로 포개진다**. 그래서 "chained ≈ direct (median 99%)"다.

#### Figure 3 (2/3) Compression

![Figure 3 step 2 Compression: a rotation fit on the top 256 principal components keeps 74% of the transfer](platos_key_figures/fig3_2_compression.png)

*Compression. 상위 256개 principal component에서 맞춘 회전은 full rotation transfer accuracy의 중앙값 74%를 유지한다. Component 16개만 쓰면 중앙값이 4%로 떨어진다.*

- 아래 슬라이더 "components kept per LLM"이 16 / 64 / 256 / all 중 **256** 에 있다. 오른쪽 막대 "transfer kept"가 **74%** 다.
- 원판 안의 옅은 대각선 점선은 각 model의 **주성분(principal component) 방향** 을 나타낸다. 압축은 이 축들 중 상위 몇 개만 남기는 것이다.

#### Figure 3 (3/3) Shared space?

![Figure 3 step 3 Shared space: both results are consistent with LLMs being rotated views of one shared, lower-dimensional space](platos_key_figures/fig3_3_shared_space.png)

*Shared space? 두 결과는 모두 LLM들이 **하나의 공유된 저차원 공간을 서로 다르게 회전해 본 것** 이라는 그림과 맞는다.*

- 세 원판이 가운데 **구(sphere)** 하나로 합쳐진다. 세 model의 점(빨강·회색·파랑)이 구 안의 **적도면(평면)** 위에서 거의 완전히 겹친다.
- 요약자 해석: 구는 고차원 hidden 공간이고, 적도면은 그 안의 **저차원 부분공간** 이다. "모든 model의 사실 key가 같은 저차원 평면 위에 있고, model마다 그 평면을 보는 각도만 다르다"는 가설을 그림으로 표현했다.
- 아래 글자 "a shared lower-dimensional structure?"는 끝에 **물음표** 가 있다. 저자들도 아직 가설로 제시한다.

### 6.2 Chaining: 계산 방법

- (A → B) 맵과 (B → C) 맵을 **합성** 한다.
  - **직접 맵 (A → C)은 쓰지 않는다**. **B를 실행하지도 않는다**. 행렬만 곱한다.
  - (A → B)의 recipient layer가 (B → C)의 donor layer가 되도록 맞춘다.
- 합성 결과는 다시 회전 + 스케일 하나다(요약자 정리).

```math
\hat{z}_C = \mu_C + s_2 R_2 \left( \hat{z}_B - \mu_B \right) = \mu_C + (s_2 s_1)\,(R_2 R_1)\,(z_A - \mu_A)
```

- 평가는 같은 끝점 layer에서 한다. 세 LLM이 **모두 회상하는** test 사실로 chain과 direct를 비교한다.
- 이 결과가 의미 있는 이유(요약자 해석)
  - 각 pair의 회전이 **그 pair에만 맞는 우연한 대응** 이라면, 이어 붙이면 오차가 쌓여 direct보다 크게 나빠야 한다.
  - 그런데 99%가 유지된다. 이는 회전들이 **추이적(transitive)** 이라는 뜻이고, 모든 model이 같은 기준 좌표계를 공유한다는 그림과 맞는다.

### 6.3 Figure 4

![Figure 4: (a) chaining retains 99% of direct accuracy, 40 of 47 chains at least 95%; (b) 256 components keep 74% of the transfer](platos_key_figures/fig4.png)

*원문 캡션: 이어 붙인 회전과 압축한 회전의 transfer accuracy. (a) 점 하나가 chain 하나다. 회색 띠는 direct 정확도의 95% 이상 구간이다. (b) Full rotation 대비 정확도다(model pair 20개의 중앙값과 IQR).*

### 6.4 (a) Chaining은 direct 정확도의 99%를 유지한다

- Chain **47개** 중 **40개** 가 direct 정확도의 **95% 이상** 을 유지한다. **92% 아래로 떨어진 chain은 없다**.
- 유지율 중앙값은 **99%** 다. 점선(direct = 100%) 오른쪽, 즉 **chain이 direct보다 나은** 경우도 여럿 있다(최대 약 103%).

대표 예시 (원문 Fig. 4a 데이터):

| Chain (A → B → C) | Chain 정확도 | Direct (A → C) | 유지율 |
|---|---|---|---|
| Gemma-2-9B → Llama-3.1-8B → Qwen2.5-7B | 44.5% | 44.7% | 99.4% |
| Qwen2.5-14B → Llama-3.1-8B → Falcon3-7B | 43.5% | 43.5% | 100.0% |
| Gemma-2-27B → Llama-3.1-8B → Qwen2.5-7B | 34.4% | 36.6% | 94.1% |
| Qwen2.5-14B → Qwen2.5-1.5B → Qwen2.5-7B | 43.1% | 46.6% | 92.5% |

- 마지막 예시는 **가장 작은 model(1.5B, 폭 1,536)을 거쳐도** 92.5%를 유지한다. 14B의 key를 훨씬 좁은 공간으로 눌렀다가 다시 펴도 정보가 대부분 남는다. 이는 아래 compression 결과와도 연결된다(요약자 해석).

### 6.5 (b) 256개 component로 transfer의 74%를 유지한다

절차:

- 각 LLM의 key(원래 폭 **1,536–5,120** 차원)를 상위 $`k`$ 개 **principal component** 로 줄인다.
- 그 $`k`$ 차원 공간 사이에서 회전을 맞춘다.
- Recipient 공간으로 되돌릴 때 **나머지 component는 학습 평균값** 으로 둔다.

요약자가 이를 수식으로 쓰면 다음과 같다. $`P_A^{(k)}, P_B^{(k)}`$ 는 각 model의 상위 $`k`$ 개 주성분을 열로 가진 행렬이다.

```math
\hat{z}_B = \mu_B + P_B^{(k)}\, s R_k \, P_A^{(k)\top} (z_A - \mu_A)
```

결과 (원문 Fig. 4b 데이터):

| Model당 component 수 | Full rotation 대비 정확도 (중앙값) | IQR |
|---|---|---|
| 16 | **4%** | 3–4% |
| 32 | 13% | 11–16% |
| 64 | 35% | 30–38% |
| 128 | 57% | 52–62% |
| **256** | **74%** | 70–81% |
| 512 | **87%** | 80–89% |
| 1,024 | 90% | 87–94% |

- 그래프는 S자 모양이다. 16 → 256 구간에서 가파르게 오르고 **256을 넘으면 이득이 줄어든다**.
- 256은 원래 폭의 **5–17%** 다(5,120 기준 5%, 1,536 기준 17%, 요약자 계산). 사실 전달에 필요한 정보 대부분이 **소수의 주성분 방향** 에 몰려 있다.
- 원문 시사점: model **pair마다 맵 하나** 를 두는 대신, **각 LLM이 공유된 저차원 공간으로 가는 회전 하나씩** 만 가지면 될지도 모른다(Figure 6).
  - 요약자 메모: 그렇게 되면 N개 model에 필요한 맵이 pair 수 $`N(N-1)`$ 개에서 $`N`$ 개로 줄어든다.

---

## 7. 결과 3: 회전으로 dark memory를 연다

### 7.1 Dark memory란

- 지금까지는 회전으로 LLM이 회상하는 내용을 **바꿨다**(Germany → France). 이번에는 공유된 기하로 **실패한 회상을 구할 수 있는지** 묻는다.
- 선행 연구([arXiv:2503.15299](https://arxiv.org/abs/2503.15299))는 LLM이 **저장은 했지만 회상하지 못하는** 사실이 있음을 보였다. 저자들은 이를 **dark memories** 라고 부른다.
- 개념 증명(proof of concept)으로, 다른 LLM의 회전한 key로 recipient의 dark memory를 **열어(unlock)** 본다.

### 7.2 Figure 5: Dark memory 열기

*원문 캡션: Unlocking a dark memory. 자기 key로는 recipient가 틀린 답("Denis Villeneuve")을 낸다. Donor의 회전한 key로는 맞는 답("Christopher Nolan")을 회상한다.*

#### Figure 5 (1/3) Own key

![Figure 5 step 1 Own key: with its own key for Interstellar, the recipient answers Denis Villeneuve](platos_key_figures/fig5_1_own_key.png)

*Own key. "Interstellar"에 대한 자기 key로, recipient는 "Denis Villeneuve"라고 답한다.*

- 질문은 영화 "Interstellar"의 감독이다.
- **RECIPIENT LLM 상자** 안의 "look up in weights"는 recipient의 weight에 저장된 기억 목록이다.
  - Dune → Denis Villeneuve
  - Titanic → James Cameron
  - Barbie → Greta Gerwig
  - **Interstellar → Christopher Nolan**: 검게 칠해진 **dark memory** 다. 저장은 되어 있지만 평소에는 꺼내지지 않는다.
- Recipient의 **own key**(파랑)에서 나간 굵은 선이 **Dune** 칸으로 간다. 그래서 read out은 "**Denis Villeneuve ✗**"다.
- 요약자 해석: Dune과 Interstellar는 둘 다 대작 SF 영화다. Recipient의 "Interstellar" key가 정확히 만들어지지 않아 **가장 가까운 이웃 기억** 을 잘못 가리킨 상황으로 볼 수 있다. 지식이 없는 것이 아니라 **질의가 빗나간** 것이다.

#### Figure 5 (2/3) Donor key

![Figure 5 step 2 Donor key: swap in the donor's rotated and scaled key for Interstellar](platos_key_figures/fig5_2_donor_key.png)

*Donor key. Donor의 "Interstellar" key를 회전·스케일해 바꿔 넣는다.*

- 왼쪽 DONOR LLM 상자에서 "Interstellar" key(빨간 막대)를 꺼낸다. 이것이 $`sR`$ (rotate + scale)을 거쳐 recipient 안의 **donor's key**(빨강)가 된다.
- 아직 lookup 선이 그려지기 전이다. Read out은 여전히 "Denis Villeneuve"다.

#### Figure 5 (3/3) Unlock

![Figure 5 step 3 Unlock: the donor's key retrieves the stored answer Christopher Nolan from the recipient's memory](platos_key_figures/fig5_3_unlock.png)

*Unlock. Donor의 key가 recipient의 기억에서 저장된 답 "Christopher Nolan"을 꺼낸다.*

- Donor's key에서 나간 굵은 빨간 선이 **Interstellar → Christopher Nolan** 칸으로 간다. 검게 잠겨 있던 dark memory 칸이 **빨간 테두리로 열린다**.
- Read out이 "**Christopher Nolan ✓**"로 바뀌고, "~~Denis Villeneuve~~ ✗"는 지워진다.
- 핵심: 답 "Christopher Nolan"은 donor가 넘겨준 것이 아니다. **Recipient 자신의 weight** 에서 나왔다. Donor는 **더 좋은 질의(key)** 만 빌려줬다.

### 7.3 Dark memory 판정

1. **Miss 모으기**: 20개 model pair에서 **miss 2,600개** 를 모은다. Miss는 donor는 직접 prompt로 회상하지만 recipient는 회상하지 못하는 test 사실이다.
2. **Dark memory 판정**: recipient가 다음 세 검사 중 **하나라도 통과** 하면 그 miss를 dark memory로 센다. 검사별 설명은 요약자 보충이다.

| 검사 | 내용 | 무엇을 보여 주나 |
|---|---|---|
| **Few-shot** | 같은 relation의 **in-context 예시 3개** 를 앞에 붙이면 맞힌다 | 질문 형식만 바로잡아 주면 꺼낼 수 있다 |
| **Paraphrase** | 질문을 **바꿔 쓴(paraphrased) prompt** 로 물으면 맞힌다 | 특정 문장 표현에서만 실패한다 |
| **Ranking** | 같은 relation의 답 후보 **최대 50개** 중에서 정답을 **1위** 로 매긴다 | 생성은 못 해도 정답을 알아보기는 한다 |

### 7.4 결과

| 단계 | 개수 | 비율 |
|---|---|---|
| Recipient의 miss | 2,600 | 100% |
| 그중 **dark memory** | **1,463** | miss의 **56%** |
| 회전한 donor key로 **회복** | **267** | dark memory의 **18%** (miss 전체로는 약 10%, 요약자 계산) |
| 가장 높은 control의 회복률 | | dark memory의 **최대 1.1%** |

- **Miss의 절반 이상(56%)은 "모르는" 것이 아니라 "못 꺼내는" 것** 이다.
- 그중 18%는 **weight 업데이트 없이** 다른 model의 회전한 key 하나만으로 열린다.
- Control(무작위·섞은 회전)은 1.1%를 넘지 못한다. 그러므로 "아무거나 넣어서 우연히 맞았다"가 아니다.

### 7.5 해석

- **사실 회상의 실패는 두 종류로 나눌 수 있다**(요약자 정리).

| 실패 유형 | 원인 | 고치는 법 |
|---|---|---|
| **Value 부재** | weight에 그 사실이 없다 | 학습(gradient descent)이 필요하다 |
| **Key 실패** (dark memory) | weight에는 있지만 model의 key가 그 기억을 제대로 가리키지 못한다 | **key만 바꿔도** 된다 |

- 원문 결론: 사실 회상의 일부 실패는 **weight가 아니라 key를 바꿔서** 구할 수 있다. 간단한 좌표 변환으로 한 LLM이 다른 LLM의 dark memory를 열 수 있다.

---

## 8. Looking Ahead

### 8.1 Figure 6: 12개 LLM을 하나의 공간에?

*원문 캡션: 12개 LLM을 하나의 representation 공간에 정렬할 수 있을까?*

#### Figure 6 (1/3) Twelve views

![Figure 6 step 1 Twelve views: each LLM has its own representation space](platos_key_figures/fig6_1_twelve_views.png)

*Twelve views. 각 LLM은 자기만의 representation 공간을 가진다.*

- 실험한 **12개 model** 이 원형으로 배치되어 있다. LLAMA 8B, LLAMA 3B, MISTRAL 7B, FALCON 7B, GRANITE 2B, DEEPSEEK 7B, GLM 9B, QWEN 1.5B, QWEN 7B, QWEN 14B, GEMMA 9B, GEMMA 27B다.
- 원판마다 **같은 모양의 다각형**(같은 사실들의 key)이 있지만 **방향이 제각각** 이다. 빨간 점("France")의 위치도 model마다 다르다.
- 가운데 빈 구는 아직 비어 있는 공통 좌표계다.

#### Figure 6 (2/3) Align

![Figure 6 step 2 Align: jointly fit a rotation and scale for each LLM](platos_key_figures/fig6_2_align.png)

*Align. LLM마다 회전과 스케일을 하나씩 **함께(jointly)** 맞춘다.*

- 각 원판에서 가운데 구("COORDINATE SYSTEM")로 선이 이어진다. Model마다 **공통 좌표계로 가는 회전 하나씩** 이다.
- 구의 적도면 위에 12개 model의 다각형이 **거의 겹쳐서** 모인다. 빨간 "France" 점들도 한곳에 뭉친다.
- 요약자 메모: 본문 실험은 pair 단위 회전과 chaining이다. 12개 model을 한꺼번에 맞추는 이 "joint" 정렬은 **앞으로의 방향을 보여 주는 개념 그림** 으로 제시되었다. 본문에 그 수치 결과는 없다.

#### Figure 6 (3/3) Shared space?

![Figure 6 step 3 Shared space: if LLMs share one underlying geometry, corresponding representations should align](platos_key_figures/fig6_3_shared_space.png)

*Shared space? LLM들이 하나의 밑바탕 기하를 공유한다면, 서로 대응하는 representation들이 정렬되어야 한다.*

- 공통 좌표계를 위에서 내려다본 모습이다. 12개 model의 점들이 각 꼭짓점 주변에 작은 구름으로 모인다. 그 평균이 검은 다각형 하나로 그려진다.
- "France"(빨강)도 12개 점이 한곳에 모인다. "France"의 **model에 의존하지 않는 위치**, 즉 플라톤적 이데아에 해당하는 그림이다(요약자 해석).

### 8.2 PRH의 기능적 증거

- 저자들은 이 결과를 **PRH의 기능적(functional) 증거** 로 읽는다. Representation은 그저 비슷한 것이 아니라 **부분적으로 바꿔 끼울 수 있다(partly interchangeable)**.
- 기존 PRH 근거는 "점수가 높다"였다. 이 글의 근거는 "**넣었더니 실제로 작동한다**"다.

### 8.3 "MLP는 Hebbian memory"와의 연결

- 이 결과는 연구실의 관점인 **MLP를 Hebbian memory로 보는 시각**([Hazy Research 블로그](https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians))과도 맞는다. 저자들은 한 LLM의 회전한 key로 **다른 LLM의 memory를 질의** 할 수 있다고 본다.
- 요약자 보충 설명(일반적인 associative memory 관점): MLP의 weight가 key–value 쌍의 외적 합처럼 동작한다고 하자.

```math
W = \sum_i v_i\, k_i^{\top}, \qquad W q = \sum_i v_i \left( k_i^{\top} q \right)
```

- 질의 $`q`$ 가 저장된 key $`k_j`$ 와 잘 맞으면 $`v_j`$ 가 꺼내진다.
- Donor의 key가 recipient key의 회전본이라면, 즉 $`sR\,k^{A}_j \approx k^{B}_j`$ 라면, 회전한 donor key를 recipient의 memory에 넣어도 같은 $`v_j`$ 가 꺼내진다.
- 이렇게 보면 dark memory는 "$`v_j`$ 는 저장되어 있지만 recipient 자신의 질의가 $`k_j`$ 와 잘 맞지 않는 상태"이고, donor의 key는 **더 정확한 질의** 다.

### 8.4 앞으로의 방향

| 방향 | 내용 |
|---|---|
| **공유 기하 이해하기** | LLM들이 **보편적인 representation 공간** 을 공유하는지 탐구한다(Figure 6). 결과가 **multi-hop reasoning**, **post-trained LLM**, **더 큰 model**, **다른 modality** 로 확장되는지 본다 |
| **더 효율적인 시스템 만들기** | 재학습 없이 model 사이에 **지식 옮기기**, 더 싼 inference를 위해 서로의 **hidden state 재사용**, latent representation으로 **직접 통신하기(Neuralese)** |

---

## 9. Limitations

원문에는 별도의 한계 절이 없다. 아래는 결과와 "앞으로의 방향"에서 드러나는 한계를 요약자가 정리한 것이다.

- **과제 범위**: **단일 hop 사실 회상** 만 시험했다. Multi-hop reasoning이나 생성 품질은 다루지 않았다.
- **Model 범위**: **base model** 만, **최대 27B** 다. Instruction tuning이나 RLHF를 거친 model과 더 큰 model은 다루지 않았다.
- **절대 수준**: 회전 transfer(41%)는 self-swap(55%)의 약 3/4다. Self-swap 자체도 key 하나만 바꾸는 개입이라 55%에 그친다. 다른 token과 layer에 남은 정보와 경쟁하기 때문이다.
- **Layer 선택에 정답 신호를 쓴다**: swap layer를 validation **transfer accuracy** 로 고른다. 공정하게 test와 분리했지만, 실제 응용에서는 layer를 고를 라벨 데이터가 필요하다.
- **사실 필터**: transfer 실험은 두 model이 **모두 아는** 사실만 쓴다. 한쪽만 아는 지식을 옮기는 경우는 dark memory 실험(18%)으로만 다룬다. Recipient가 **아예 저장하지 않은** 사실을 옮기는 것은 이 방법으로는 원리상 어렵다. Value는 recipient의 weight에서 나오기 때문이다.
- **Dark memory 판정**: 특정한 검사 세 가지(few-shot, paraphrase, ranking)에 의존한다.
- **Figure 6은 가설이다**: 12개 model의 공통 공간은 개념 그림이고, 정량 결과는 pair·chain·compression 실험뿐이다.
- **공개 자료**: code, 데이터, 맵 공개 링크가 없다.

---

## 10. Takeaways

1. **가장 단순한 맵이 거의 최선이다**
   - 회전 하나와 스케일 하나가 ridge, whitening, MLP보다 거의 항상 같거나 낫다.
   - 두 LLM의 사실 key 공간이 **거의 등거리(isometric) 관계** 라는 뜻이다. 유연한 맵이 이기지 못한다는 점은 오히려 **공통 구조가 강하다** 는 증거다(요약자 해석).

2. **스케일은 디테일이 아니다**
   - Least-squares와 ridge는 정렬 오차 때문에 출력을 줄인다. Recipient는 평소 크기의 key를 기대한다.
   - Frobenius norm 비율로 스케일을 지키는 것만으로 ridge가 경쟁력을 되찾는다.

3. **"비슷하다"와 "쓸 수 있다"는 다르다**
   - PRH의 mKNN은 처음 5% layer를 고르고, 그 layer에서는 transfer가 4.5%뿐이다.
   - Representation 수렴을 주장하려면 **개입(swap)으로 기능을 검증** 해야 한다는 방법론적 교훈이다.

4. **공통 공간은 합성 가능하고 저차원이다**
   - Chain이 99%를 유지한다. 256차원으로 74%가 남는다.
   - 12개 model이 각자 **회전 하나로 공통 공간에 들어갈 수 있다** 는 가설을 뒷받침한다. 실현되면 N개 model에 $`N(N-1)`$ 개가 아니라 N개의 맵만 있으면 된다.

5. **"모른다"와 "못 꺼낸다"는 다르다**
   - Miss의 56%가 dark memory다. 그중 18%가 다른 model의 key로 열린다.
   - 회상 실패의 일부는 **지식 부재가 아니라 질의(key) 실패** 다.

6. **앞서 정리한 문서들과의 연결** (요약자 해석)
   - *Neuron Basis Part 2* 는 unlearning된 model이 지식을 **지우지 않고 숨긴다** 는 것을 보였다. Cloze scoring에서 여전히 정답이 1위였다.
     - 이 글의 "다른 model의 key로 dark memory를 연다"는 방법은 **unlearning이 정말 지웠는지 점검하는 도구** 가 될 수 있다.
     - 원래 model의 key를 회전해 unlearned model에 넣었을 때 답이 나온다면, 그 지식은 weight에 남아 있는 것이다.
   - *LLMs Memorize Their Own Hallucinations* 와 함께 보면, 사실 회상은 **value 쪽**(거짓 value를 저장)과 **key 쪽**(맞는 value를 못 가리킴) 양쪽에서 실패할 수 있다. 이 글은 후자를 다룬다.
   - *Neuron Basis* 시리즈가 neuron output을 token 공간에 선형으로 대응시켰듯, 이 글은 **model과 model** 을 회전으로 대응시킨다. 둘 다 "representation 공간 사이에 단순한 선형 대응이 있다"는 같은 방향의 증거다.

---

## 용어 정리

| 용어 | 뜻 |
|---|---|
| **Platonic Representation Hypothesis (PRH)** | 서로 다른 neural network들이 현실에 대한 공유 representation으로 수렴한다는 가설 |
| **Donor / Recipient** | representation을 **주는** model / **받아서 쓰는** model |
| **Hidden state** | 특정 token, 특정 layer에서의 residual stream 벡터 |
| **Key** | 주어 마지막 token 위치에서 앞~중간 layer가 만든, 사실 검색용 질의 벡터 |
| **Value** | key로 weight(MLP 기억)에서 꺼내는 답 정보 |
| **Swap** | recipient의 hidden state 하나를 다른 벡터로 덮어쓰는 개입 |
| **Transfer accuracy** | swap 후 recipient가 donor의 답을 내는 비율 |
| **Self-swap** | 같은 model 안에서 자기 key끼리 바꿔 끼우는 기준선 |
| **Orthogonal Procrustes** | 두 점 집합을 가장 잘 포개는 회전을 SVD로 닫힌 형태로 구하는 문제 |
| **Semi-orthogonal map** | 차원이 다른 공간 사이의 회전. 한쪽 방향으로만 직교성이 성립한다 |
| **Frobenius norm** | 행렬 원소 제곱합의 제곱근. 여기서는 key 구름 전체의 "퍼짐" |
| **Thin SVD** | 0이 아닌 특이값 부분만 남긴 특이값 분해 |
| **Ridge regression** | L2 penalty를 둔 선형 회귀. 맵을 임의의 선형 변환으로 맞춘다 |
| **Whitening** | 공분산을 단위행렬로 만드는 변환 |
| **Wasserstein Procrustes** | 짝 정보 없이 optimal transport와 Procrustes를 번갈아 풀어 두 점 구름을 정렬하는 방법 |
| **mKNN** | mutual k-nearest-neighbor alignment. 두 공간에서 이웃 집합이 겹치는 정도 |
| **Holm correction** | 여러 번 검정할 때 위양성을 막는 다중비교 보정 |
| **Principal component (PC)** | 데이터 분산이 가장 큰 방향. 상위 k개만 남기는 것이 PCA 압축 |
| **IQR** | 사분위 범위(25–75%) |
| **Chaining** | A → B, B → C 회전을 곱해 A → C 맵을 만드는 것 |
| **Dark memory** | weight에 저장되어 있지만 model이 직접 prompt로는 회상하지 못하는 사실 |
| **Neuralese** | 사람 언어 대신 latent representation으로 model끼리 직접 통신하는 것 |

---

## References & Links

- 원문: https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- Platonic Representation Hypothesis: [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)
- Representation similarity (CKA): [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
- 사실 회상의 key: [arXiv:2012.14913](https://arxiv.org/abs/2012.14913), [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
- 사실 회상의 value: [arXiv:2304.14767](https://arxiv.org/abs/2304.14767)
- Orthogonal Procrustes: https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem
- Ridge regression 맵: [arXiv:1309.4168](https://arxiv.org/abs/1309.4168)
- Whitened rotation (vecmap): https://github.com/artetxem/vecmap
- Trained MLP 맵: [arXiv:2503.04429](https://arxiv.org/abs/2503.04429)
- Wasserstein Procrustes: [arXiv:1805.11222](https://arxiv.org/abs/1805.11222)
- Dark memories 선행 연구: [arXiv:2503.15299](https://arxiv.org/abs/2503.15299)
- MLPs as Hebbian memories: https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians

<sub>작성 메모: Figure 1–6은 원문 페이지에 코드(inline SVG)와 애니메이션으로 그려져 있어 이미지 주소가 없다. 그래서 원문 페이지를 브라우저로 열어 각 그림과 애니메이션의 모든 단계(총 14장)를 화면 그대로 캡처해 `platos_key_figures/` 폴더에 넣었다. 요약자가 새로 그린 그림은 없다. Hero image는 원문 이미지 주소를 그대로 썼다. Pair별 수치(Fig. 2a), chain별 수치(Fig. 4a), component별 IQR(Fig. 4b)은 원문 그림의 데이터에서 옮겼다. 다음은 원문에 없는 요약자 보충이다: mKNN 정의식, Procrustes 최소화 식, 계산 절차, semi-orthogonal 표, least-squares 스케일 부등식, rank 설명, chaining 합성식, compression 식, Hebbian memory 식, 각종 비율 계산(4/60, 267/2,600, 256/폭). "(요약자 해석)" 표시는 원문에 없는 해석이다. 수식은 GitHub 전용 문법(```` ```math ```` 블록과 `` $`...`$ ``)으로 썼다.</sub>
