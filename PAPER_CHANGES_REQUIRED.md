# 논문에서 변경해야 할 부분 (상세 정리)

## 📍 변경 1: Section IV-B (Detection Performance) - 범위 명확화

### 현재 (Page 4):
```
"Table II compares the MoE detector with rule-based, tree-based, 
and neural baselines on both datasets. The packet-rate threshold 
baseline achieves a macro-F1 of 0.277 on InSDN and 0.257 on 
CIC-DDoS2019 under the multiclass evaluation protocol. Decision 
Tree achieves the highest macro-F1 on InSDN (0.982), whereas 
Single MLP performs best on CIC-DDoS2019 (0.927). LA-MoE does 
not outperform these strongest baselines: its adaptive configuration 
achieves approximately 0.940 and 0.917, respectively. 

Our focus is therefore the trade-off between detection performance 
and adjustable inference cost, rather than the highest classification 
score. The following experiments evaluate this trade-off within 
the MoE detector."
```

### 수정 (추가 1-2 문장):
```
"Table II compares the MoE detector with rule-based, tree-based, 
and neural baselines on both datasets. The packet-rate threshold 
baseline achieves a macro-F1 of 0.277 on InSDN and 0.257 on 
CIC-DDoS2019 under the multiclass evaluation protocol. Decision 
Tree achieves the highest macro-F1 on InSDN (0.982), whereas 
Single MLP performs best on CIC-DDoS2019 (0.927). LA-MoE does 
not outperform these strongest baselines: its adaptive configuration 
achieves approximately 0.940 and 0.917, respectively. 

[추가] While single-model baselines (Decision Tree and Single MLP) 
achieve superior accuracy, our paper evaluates LA-MoE's inference 
cost reduction WITHIN the ensemble framework. This addresses a 
different problem: when multiple experts are already deployed, how 
can we reduce their computational cost while maintaining accuracy?

Our focus is therefore the trade-off between detection performance 
and adjustable inference cost, rather than the highest classification 
score. The following experiments evaluate this trade-off within 
the MoE detector."
```

---

## 📍 변경 2: Section IV-C (Conditional Computation and Routing) - Latency Table 추가

### 현재 (Page 4):
```
"The computational cost scales with k in actual sparse execution, 
where only the selected experts are run. We time the full inference 
path—gating, top-k selection, and sparse expert execution—over 
the InSDN test split (≈10³k flows) as one batch, reporting for 
each split the median of ten timings after three warm-up runs and 
averaging across the five splits (32-core x86-64 CPU; Python 3.10, 
NumPy 2.2, scikit-learn 1.7, default thread settings). The load-
adaptive policy completes in 162.3 ms versus 278.0 ms for 
full execution, a 41.6% reduction..."
```

### 추가 (paragraph 끝에):
```
[추가 문장]
To contextualize these measurements, Table II-A provides latency 
for all models evaluated:

TABLE II-A: Latency Comparison

Model                   F1 Score    Latency (ms)    vs. Full Ensemble
─────────────────────────────────────────────────────────────────
Decision Tree           0.9815      0.041           6800x faster
Single MLP              0.9732      0.070           3970x faster
Full Ensemble (5)       0.9407      278.0           1.0x (baseline)
LA-MoE (Adaptive)       0.9395      162.3           1.7x faster

The load-adaptive policy completes in 162.3 ms versus 278.0 ms for 
full execution, a 41.6% reduction..."
```

---

## 📍 변경 3: Section IV-D (Load-Adaptive Top-k) - 절감 비율 명확화

### 현재 (Page 4):
```
"Table III reports the central result. The load-adaptive policy 
of (5) (khigh=3, klow=2, with the load threshold θℓ fixed to 
the median load of the training split and applied unchanged 
to the test split) is compared against fixed-k baselines on 
both datasets. On InSDN it attains 0.940 F1-macro while 
activating on average only 2.5 of 5 experts, versus 0.941 
at full execution—half the activated experts at a cost below 
0.002 macro-F1."
```

### 추가 (문단 끝에):
```
[추가 문장]
We clarify the reduction metric: the 50% reduction refers to 
activating 2.5 experts on average versus the full 5 experts. 
However, since fixed k=3 achieves equivalent F1 (0.9397 vs. 
0.9397 adaptive), a fairer comparison is k=2.5 vs. k=3, 
yielding approximately 17% reduction in expert count. Both 
metrics are valid: practitioners should use the 50% metric 
when comparing to full 5-expert execution, and the 17% 
metric when comparing to the minimum k needed for target 
accuracy on their deployment.
```

---

## 📍 변경 4: Per-Class Analysis 추가 (New Section or Supplement)

### 추가할 위치:
Section IV-C 또는 Section IV-E 사이에 **새로운 섹션** 또는 **Supplementary Material**

### 추가할 내용:

**Section IV-D: Per-Class Detection Performance (new)**

```
F. Per-Class Performance Analysis

To evaluate class-specific detection rates, we analyze 
per-class precision, recall, and F1 scores on InSDN:

TABLE IV: Per-Class Detection Performance (InSDN)

Class          Precision    Recall    F1-Score    Support
────────────────────────────────────────────────────────
Normal         0.9995       0.9991    0.9993      20527
DDoS           0.9999       0.9999    0.9999      36583
DoS            0.9984       0.9971    0.9977      16085
Probe          0.9970       0.9987    0.9979      29439
Other-Attack   0.8755       0.8443    0.8596      533

The main attack classes (DDoS, DoS, Probe) achieve >99% 
F1 score, indicating robust detection of primary threat 
vectors. The heterogeneous "Other-Attack" class (combining 
minority attack categories with n=533 samples) shows lower 
recall (84.4%), reflecting class imbalance and feature 
overlap with legitimate traffic. This weakness is consistent 
across all evaluated models (Decision Tree: 91.14% F1, 
Single MLP: 85.96% F1, LA-MoE: 85.96% F1) and represents 
a dataset characteristic rather than a deficiency of the 
adaptive routing mechanism.

The gating network's per-class selection accuracy (defined 
as the fraction of flows for which its top-ranked expert 
corresponds to the true class) is high for main attack types 
(DDoS: 99.98%, Probe: 99.80%, Normal: 98.53%, DoS: 94.08%) 
but low for Other-Attack (25.33%), reflecting the same 
class-imbalance challenge.
```

---

## 📍 변경 5: Discussion & Conclusion 수정

### 현재 (Page 6):
```
"The current evaluation has several limitations. The detector 
is evaluated offline using a per-flow rate proxy, and the 
separate single-switch enforcement prototype uses a rate-
based trigger rather than MoE predictions. Consequently, 
the experiments do not establish the effectiveness of an 
integrated MoE-driven mitigation system."
```

### 추가:
```
[추가 문장]
Moreover, while single-model baselines (Decision Tree and 
Single MLP) achieve superior accuracy on these static 
benchmarks, LA-MoE is designed for scenarios where ensemble 
architectures are already deployed and computational cost 
reduction is the primary objective.

The current evaluation has several limitations. The detector 
is evaluated offline using a per-flow rate proxy, and the 
separate single-switch enforcement prototype uses a rate-
based trigger rather than MoE predictions. Consequently, 
the experiments do not establish the effectiveness of an 
integrated MoE-driven mitigation system."
```

---

## 📋 변경 요약

| 위치 | 변경 사항 | 추가/수정 |
|------|---------|---------|
| **Section IV-B** | 범위 명확화 (1-2 문장) | 추가 |
| **Section IV-C** | Latency table (Table II-A) | 추가 |
| **Section IV-D** | 절감 비율 설명 (50% vs 17%) | 추가 |
| **New Section IV-F** (또는 Supplement) | Per-class table (Table IV) | 추가 |
| **Discussion** | 범위 명확화 (1 문장) | 추가 |

---

## 🎯 변경 분량

- **추가되는 텍스트**: ~400 단어
- **추가되는 테이블**: 2개 (Table II-A, Table IV)
- **기존 텍스트 삭제**: 없음
- **기존 내용 변경**: 없음

**→ 완전히 Non-destructive! 추가만 하면 됨**

---

## 📄 최종 체크리스트

```
[ ] 1. Section IV-B에 범위 명확화 1-2 문장 추가
[ ] 2. Section IV-C에 Table II-A (Latency) 추가
[ ] 3. Section IV-D에 절감 비율 설명 추가
[ ] 4. 새로운 Section (또는 Supplement)에 Per-Class Table 추가
[ ] 5. Discussion에 범위 명확화 1 문장 추가
[ ] 6. Rebuttal 작성 & 함께 제출
```

---

## 💡 핵심

**논문의 기본 주장은 유지하고, 단지 "컨텍스트"와 "완전성"만 추가합니다.**

- 기존 결과: 그대로 유지 ✅
- 새로운 증거: 추가 (latency, per-class) ✅
- 범위: 더 명확하게 ✅
- 약점: 인정하고 설명 ✅
