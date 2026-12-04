# CellGemma — 섭동 반응 예측 모델 정리

> 서베이 Track D 자료. 2026년 12월 3일 기준.
> 1차 출처: [google/cellgemma-e4b 모델 카드](https://huggingface.co/google/cellgemma-e4b)
> preprint: Wang et al., *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma*, 2026.12.01

**인용 시 주의.** preprint가 bioRxiv나 arXiv가 아니라 Google 자체 서버(storage.googleapis.com)에 PDF로만 올라가 있다. DOI가 없으므로 인용 형식을 저널 규정에 맞춰 정해두고, 정식 게재되면 교체할 것. 아래 수치는 모델 카드와 preprint 요약 보도를 교차 확인한 것이며, 논문에 쓰기 전 preprint 본문에서 직접 확인해야 한다.

---

## 1. 무엇을 푸는 모델인가

세포에 약물이나 유전자 조작을 가했을 때 **전사체가 어떻게 바뀌는지**를 예측한다. 목적은 가상 스크리닝이다. 화합물 수만 개를 실험 없이 걸러내는 것.

앞선 세 축과의 관계:

| 축 | 질문 | 대상 |
| --- | --- | --- |
| A. 구조 예측 (AlphaFold) | 이 분자들은 어떤 모양으로 붙는가 | 정적 구조 |
| B. 단백질 설계 (AlphaProteo) | 원하는 표적에 붙는 단백질을 만들 수 있는가 | 새 서열 |
| C. 유전체 조절 (AlphaGenome) | 비번역 변이가 발현을 어떻게 바꾸는가 | 정적 서열→기능 |
| **D. 섭동 반응 (CellGemma)** | **개입했을 때 세포가 어떻게 반응하는가** | **개입 전후의 변화** |

축이 하나 더 늘었다기보다 **시간축이 생겼다**고 보는 편이 정확하다. A·B·C가 정적인 상태를 다룬다면 D는 개입 전후의 변화를 다룬다.

---

## 2. 프레임워크 — 2단계와 잔차 예측

```mermaid
flowchart LR
    P["프롬프트 입력<br/>섭동 기술 · 농도<br/>기준 세포 발현<br/>mean-shift 예측"]
    M["CellGemma<br/>Gemma 4 E4B<br/>유효 4.5B · 42층<br/>유전자 = 토큰 1개"]
    R["순위 목록<br/>+GENE / -GENE<br/>잔차만 예측"]
    D["ExpressionDecoder<br/>데이터셋별 MLP<br/>발현량 · LFC"]
    B["mean-shift 베이스라인"]

    P --> M --> R --> D
    B -. "입력으로 들어가고" .-> P
    B -. "여기에 대고 평가한다" .-> D
```

### 1단계: CellGemma

Gemma 4 E4B 기반 **디코더-온리 언어모델**이다. 생물학 전용 아키텍처가 아니다.

- 총 8B 파라미터, **유효 4.5B** (Per-Layer Embeddings로 층마다 자체 토큰 임베딩 테이블)
- 42층, 컨텍스트 16K, 텍스트 전용, BF16
- 로컬 슬라이딩 윈도우(512 토큰) 어텐션과 글로벌 어텐션을 교차. 글로벌 층은 통합 K/V와 p-RoPE로 장문 메모리 절감

**입력 프롬프트 구조:**

```
<과제 설명 preamble>
<섭동 기술>
  - 저분자: 이름 + SMILES + 농도
  - 유전자 조작: 지식그래프 문장
  - 사이토카인: 유전자명 + 문장
  - 임상 처치: 평이한 이름
  - 조합: 나란히 나열
Source: <기준 세포의 상위 1,000개 발현 유전자, 순위순>
Mean Global prediction: <데이터셋 전체 평균 이동 예측, 순위순>
```

**출력:** `+GENE` / `-GENE` 형태의 순위 목록.

전처리는 학습과 동일하게 맞춰야 한다. pseudobulking → 단백질 코딩 서브셋 → library-size 정규화 → log1p.

### 2단계: ExpressionDecoder

데이터셋별 작은 MLP가 순위 목록과 기준 발현을 연속값(발현량, log-fold change)으로 복원한다.

**CellGemma 체크포인트는 하나인데 디코더는 데이터셋마다 따로다.**

| 범주 | 제공 디코더 |
| --- | --- |
| 저분자 | tahoe, l1000, emeraldbay, sciplex |
| CRISPR | nadig/replogle, vcc, norman |
| 사이토카인·임상 | parse, dong, tisch |

정규화 방식이나 시퀀싱 기술이 다른 어세이(벌크 vs 단일세포)에 적용하려면 매칭 데이터로 재학습해야 한다.

### 핵심 설계 두 가지

**유전자 심볼이 토큰 하나다.** 기본 어휘 약 282K에 사람 단백질 코딩 유전자 심볼 약 20K개를 추가했다. `TP53`가 subword로 쪼개지지 않는다. 어휘 밖 심볼은 기본 토크나이저로 폴백한다.

> Track C의 Evo 2가 염기를 토큰으로 쓰는 것과 나란히 놓으면 "생물학 어휘를 토크나이저 수준에 박아 넣는다"는 공통 전략이 보인다. 그리고 A·B·C가 생물학 전용 아키텍처를 설계한 것과 달리 D는 범용 LLM을 그대로 쓴다. **도메인 지식이 아키텍처에서 토크나이저와 데이터로 이동했다.**

**전체 반응이 아니라 잔차를 예측한다.** 섭동 간에 공통으로 나타나는 반응은 mean-shift 베이스라인이 이미 잡으므로, 모델은 거기서 벗어나는 부분만 맡는다. 영리한 설계지만 성능 해석에 문제를 만든다(§4).

---

## 3. 학습 데이터

**사전학습 (비섭동 단일세포 데이터)**
- CZ CELLxGENE Discover
- Human Cell Atlas
- scBaseCount (24종)
- WikiCrow 유전자 요약

세포 타입 주석 같은 과제가 사전학습에 포함됐다.

**파인튜닝 (섭동 데이터셋 10종)**

| 범주 | 데이터셋 |
| --- | --- |
| 저분자 | Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000 |
| 유전 | Norman CRISPRa, Nadig & Replogle Perturb-seq, Virtual Cell Challenge |
| 사이토카인·임상 | Parse 10M PBMC, Dong PBMC, TISCH2 임상 코호트 |

모델 카드는 데이터셋 10종을 나열하지만 총 세포 수는 밝히지 않는다.

---

## 4. 성능 — 그리고 베이스라인 순환 문제

10개 벤치마크, 32개 홀드아웃 설정, Pearson Δ로 평가. **32개 전부에서 mean-shift 베이스라인을 이겼다.**

| 지표 | CellGemma | mean-shift | TxPert |
| --- | --- | --- | --- |
| 전체 32개 설정 평균 | **0.426** | 0.285 | 0.250 |
| 달성 가능 신호 회복률 (DE 상관) | **49%** (0.489) | 33% (0.327) | 31% (0.308) |

설정별 주요 수치:

| 설정 | CellGemma | mean-shift | 마진 |
| --- | --- | --- | --- |
| Tahoe, Unseen Perturbation | 0.56 ± 0.02 | 0.26 ± 0.02 | 큼 |
| Norman, Both Genes Seen | 0.74 ± 0.02 | 0.53 ± 0.05 | 큼 |
| TISCH, Cross-Study | 0.28 ± 0.02 | 0.05 ± 0.01 | 큼 |
| SciPlex, Unseen Perturbation | 0.28 ± 0.02 | 0.10 ± 0.01 | 큼 |
| Norman, One Gene Seen | 0.49 | 0.46 | 작음 |
| L1000, Unseen Cell Line | 0.15 | 0.13 | 작음 |
| Dong, Unseen Cell Type | 0.53 | 0.50 | **SD 범위 겹침** |

### 반드시 짚어야 할 세 가지

**① 베이스라인이 모델 설계의 일부다.** CellGemma는 mean-shift에 대한 잔차를 예측하도록 설계됐는데, 바로 그 mean-shift가 주 비교 대상이다. 구조적으로 지기 어려운 비교다. "32개 전부에서 이겼다"는 주장의 무게를 이 사실과 함께 읽어야 한다.

**② 마진이 작은 칸이 섞여 있다.** 위 표 아래쪽 세 줄. 특히 Dong "Unseen Cell Type"은 표준편차 범위가 겹친다. 평균값만 보면 전승처럼 보이지만 설정별로는 그렇지 않다.

**③ 같은 조건에서 비교된 경쟁 모델이 적다.** 다른 공개 모델은 32개 설정 중 11~30개에서만 돌릴 수 있었다. 커버리지가 넓다는 건 진짜 장점이지만, 동시에 공정 비교가 성립하는 구간이 좁다는 뜻이기도 하다.

**보조 관찰.** Rhaister라는 요약통계 베이스라인은 13개 seen-perturbation 설정에서 mean-shift를 이긴다(0.429 대 0.375). 같은 구간에서 CellGemma는 0.505. 다만 Rhaister는 미지 화합물·미지 기전·유전 스크린·임상 코호트를 커버하지 못해 전체 점수는 0.148이다.

---

## 5. CAR-T 실험 — wet lab 검증

**협업:** UPenn (Carl H. June, Daniel J. Baker)

**문제:** 갑상선암 세포가 GPNMB를 너무 적게 발현해 CAR-T가 표적하지 못한다. GPNMB를 올려줄 약물을 찾아라.

**가상 스크리닝:** 유전자 19,880개 전장 스크린 + 화합물 15,000개 스크린, 총 100만 건 넘는 시뮬레이션.

**실험:** 상위 10개 중 5개를 표적 다양성과 구입 가능성 기준으로 선정(엄격한 순위순이 아님).

| 화합물 | 예측 순위 | 결과 |
| --- | --- | --- |
| NVP-BHG712 | 1 | 세 세포주 모두 GPNMB 상승, 두 곳에서 CAR-T 살상 개선 |
| Tesaglitazar | 2 | 효과 없음 |
| TGX-221 | 3 | 효과 없음 |
| Marimastat | 7 | 한 세포주에서만 |
| DMH-1 | 8 | 한 세포주에서만 |

### 한계

- 유세포분석 반복이 조건당 2회, CAR-T 실험 T세포 공여자가 **2명**
- **기존 비(非)AI 스크리닝과의 비교가 없다** — 가장 큰 공백
- 동물·환자 실험 없음
- **종양 선택성 미검증.** GPNMB는 멜라닌세포·파골세포·수지상세포 등 정상 조직에도 발현된다
- Google 블로그는 "종양 세포가 제거됐다"고 표현하는데 preprint 캡션에는 그 서술이 없다는 지적이 있다. **수치와 표현 모두 1차 출처에서 확인할 것**
- 모델 카드 명시: "임상 진단이나 의료 결정에 사용해서는 안 된다"

---

## 6. 계보

```
C2S-Scale 27B (2025.10)          CellGemma E4B (2026.12)
  Yale 협업                        UPenn 협업
  27B                      →       유효 4.5B (약 1/6)
  silmitasertib + 인터페론          NVP-BHG712
  항원제시(MHC-I) 약 50% 증가        GPNMB 상승 + CAR-T 살상 개선
```

두 모델 모두 **"LLM이 가설을 내고 wet lab이 검증한다"**는 같은 형식을 따른다. Track B의 "설계하고 합성해서 측정한다"와는 검증의 성격이 다르다. **D축은 기존 약물을 재배치할 뿐 새 분자를 만들지 않는다.**

---

## 7. 접근과 라이선스

| 항목 | 내용 |
| --- | --- |
| 가중치 | Hugging Face `google/cellgemma-e4b` |
| 라이선스 | **Apache 2.0** (모델 카드상 의도된 용도는 연구용) |
| 디코더 | 데이터셋별 사전학습 디코더 포함 |
| 데모 | Hugging Face Spaces, Colab, Google AI Studio |
| 실행 | 단일 GPU에서 추론 가능 |

### 개방성 논점

같은 DeepMind 안에서도 모델마다 전략이 갈린다.

| 모델 | 공개 수준 |
| --- | --- |
| AlphaProteo | 비공개 |
| AlphaGenome / AlphaGenome 2 | API 전용 |
| AlphaFold3 | 비상업 라이선스 (2024.11~) |
| **CellGemma** | **Apache 2.0 오픈 웨이트** |

공개 전략이 조직의 방침이 아니라 **모델별 위험 평가의 결과**라는 뜻이다. 그렇다면 무엇이 그 평가를 가르는지가 물어볼 가치가 있는 질문이 된다. 서베이에서 조직 단위로 뭉뚱그리지 말 것.

---

## 8. 실제 추론 데모 관찰 (A549 폐암 세포 + Trametinib)

Hugging Face Space 데모 환경에서 비처리 폐암 세포주(`Untreated A549 Cell #0`)에 MEK 억제제인 **Trametinib (0.50 µM)**을 주입하는 조건으로 실제 추론을 실행해 출력 구조와 생물학적 해석 범위를 확인했다(추론 소요 시간 약 10.2초).

### 출력 결과 요약 (45 Upregulated / 45 Downregulated)

| 방향 | 상위 예측 유전자 | 기능 요약 | 예측 변화율 (LFC) |
| --- | --- | --- | --- |
| **상향 (`+`)** | `+MYH9` | Myosin-IIA Contractile Motor | +42.7% (+0.36) |
| **상향 (`+`)** | `+TRIO` | Rho/Rac Cytoskeleton Relay | +39.7% (+0.33) |
| **상향 (`+`)** | `+EEF2` | Elongation Factor eEF2 | +39.0% (+0.33) |
| **상향 (`+`)** | `+PABPC1` | mRNA Poly(A) Translation Hub | +38.7% (+0.33) |
| **상향 (`+`)** | `+PPP1R15A` | GADD34 Stress Phosphatase | +38.3% (+0.32) |
| **하향 (`-`)** | `-ARHGAP26` | FAK/Rho Migration Regulator | -29.8% (-0.35) |
| **하향 (`-`)** | `-ARHGAP5` | p190-B RhoGAP Motility Relay | -27.9% (-0.33) |
| **하향 (`-`)** | `-LRP1` | LRP1 Invasion Receptor | -27.3% (-0.32) |
| **하향 (`-`)** | `-STC1` | Stanniocalcin-1 Secreted Signal | -26.8% (-0.31) |
| **하향 (`-`)** | `-NPC1` | Cholesterol Trafficking Pore | -25.9% (-0.30) |

### 데모 실행에서 확인된 구조적 특징 및 한계

1. **수치의 텍스트 순위화(Rank-encoding)와 복원:**
   - 원본 scRNA-seq의 연속형 발현량 숫자를 직접 넣지 않고, 발현량 상위 1,000개 유전자 심볼을 내림차순 나열한 자연어 문장(`Source:`)으로 변환해 입력한다.
   - 모델이 출력한 `+GENE`/`-GENE` 순위 목록을 별도의 `ExpressionDecoder`가 받아 기준 발현량 대비 `% shift`와 `LFC` 수치로 재구성한다.
2. **세포 생사(Viability) 직접 판정 불가:**
   - 예측 결과는 전사체 변화(기전 반응)에 국한되며 세포의 사멸 여부를 직접 출력하지 않는다.
   - 위 A549 + Trametinib 결과에서도 직접적인 세포자살(Apoptosis) 마커(`CASP3`, `BAX` 등) 대신 통합 스트레스 반응 마커(`+PPP1R15A`) 상승과 침윤·이동성 조절 인자(`-LRP1`, `-ARHGAP26`, `-ARHGAP5`) 억제가 상위권에 포착된다. 즉, **약물에 의한 스트레스 유발 및 전이·성장 억제 기전은 포착하지만, 실제 사멸 여부는 다운스트림 표현형 검증이 별도로 필요함**을 보여준다.
3. **개인 맞춤형 정밀의료 적용의 간극:**
   - 기술적으로는 환자 유래 단일세포 데이터를 `Source:`에 입력해 개인별 약물 반응을 시뮬레이션할 수 있는 형태를 갖추었으나, ① 종양 미세환경(TME)·면역계·약동학(체내 독성/대사) 미반영, ② 병원별 시퀀싱 프로토콜 차이에 따른 디코더 재학습 필요성, ③ 약 49% 수준의 신호 복원율 한계로 인해 실제 임상 처방이 아닌 **후보 물질 1차 선별(가상 스크리닝) 연구 단계**에 머물러 있다.

---

## 9. 모델 카드가 명시한 한계

- **비대화형.** 대화용으로 설계되지 않았고 프롬프트 엔지니어링으로 대화형이 되지 않는다. 지시 따르기 안전 튜닝을 거치지 않았다
- 임상 진단·환자 치료·의료 결정 금지. 예측은 실험 검증이 필요하다
- 디코더는 데이터셋 캘리브레이션에 의존한다
- 출력이 유전자 목록이라 통상적 대화 안전 위험은 직접 적용되지 않지만, 다운스트림 해석의 위험은 남는다
- 학습 데이터 편향 가능성
- **프롬프트 형식이 고정이다.** 학습 템플릿에서 벗어나면 예측 품질이 떨어진다

---

## 10. 서베이에 쓸 때

**넣을 자리**
- 분류체계에 Track D(섭동 반응) 추가 — A·B·C가 정적, D가 동적
- 평가 절에 **베이스라인 순환**을 네 번째 평가 공백으로 추가. Track A의 암기 논쟁, B의 표적 의존성, C의 개인 유전체 미검증과 같은 병의 다른 증상
- 개방성 절에 "같은 조직, 다른 전략" 사례로
- 아키텍처 수렴 논의에 **"전용 아키텍처 → 범용 LLM"** 움직임 추가. CellGemma가 들어와야 비로소 보이는 축이다
- 한계·해석 절에 **전사체 예측과 표현형(세포 사멸/임상 효능) 간의 간극** 사례로 A549+Trametinib 추론 사례 활용 가능

**조심할 것**
- preprint에 DOI가 없다
- 공개된 지 며칠 안 돼 독립 검증·재현 보고가 전무하다. 최신성은 장점이지만 "검증되지 않았다"고 명시할 것
- CAR-T 결과를 요약 보도가 아니라 preprint 본문에서 확인할 것

---

## 참고

- [google/cellgemma-e4b 모델 카드](https://huggingface.co/google/cellgemma-e4b) — 1차 자료
- [Google Blog, C2S-Scale 27B (2025.10.15)](https://blog.google/technology/ai/google-gemma-ai-cancer-therapy-discovery/) — 전임 모델
- [The Menon Lab — 갑상선암 결과 분석](https://themenonlab.blog/blog/cellgemma-google-deepmind-cell-drug-response-model)
- [Ultrathink — preprint 벤치마크 분석](https://ultrathink.ai/news/deepmind-cellgemma-beats-mean-shift-baseline)