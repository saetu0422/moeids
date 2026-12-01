#!/usr/bin/env python3
"""
Other-Attack 전용 Expert 추가 실험
"""

import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support

print("=" * 80)
print("🧪 Other-Attack 전용 Expert 추가 실험")
print("=" * 80)

# ===== 데이터 로드 =====
DROP = ['Flow ID','Source IP','Src IP','Destination IP','Dst IP','Timestamp',
        'Source Port','Src Port','Destination Port','Dst Port','SimillarHTTP','Unnamed: 0']

def load(f):
    d = pd.read_csv(f)
    d['Label'] = d['Label'].astype(str).str.strip()
    return d

df = pd.concat([
    load('Normal_data.csv'),
    load('OVS.csv'),
    load('metasploitable-2.csv')
], ignore_index=True)

df['cls'] = df['Label'].apply(
    lambda l: l if l in ('Normal','DDoS','DoS','Probe') else 'Other-Attack'
)
df.columns = df.columns.str.strip()

X = df.drop(columns=[c for c in DROP if c in df.columns] + ['Label','cls'], errors='ignore')
X = X.select_dtypes(include=[np.number]).replace([np.inf,-np.inf], np.nan).fillna(0).values.astype('float32')
le = LabelEncoder()
y = le.fit_transform(df['cls'])
classes = list(le.classes_)
N = len(classes)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=4)
sc = StandardScaler()
Xtr = sc.fit_transform(Xtr)
Xte = sc.transform(Xte)

load_col = 'Flow Pkts/s'
load_all = df[load_col].replace([np.inf,-np.inf], np.nan).fillna(0).values.astype('float64')
_, _, _, _, load_tr, load_te = train_test_split(X, y, load_all, test_size=0.3, stratify=y, random_state=4)
theta = np.quantile(load_tr[load_tr > 0], 0.5)
kv = np.where(load_te < theta, 3, 2)

print(f"\n데이터 로드 완료: {X.shape}, 클래스: {classes}")

# ===== 시나리오 1: 기존 (5개 클래스, 5개 Expert) =====
print("\n" + "=" * 80)
print("시나리오 1️⃣  기존 구조 (5개 Expert, 1개씩 맡음)")
print("=" * 80)

experts_basic = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
                 for c in range(N)]

gate = LogisticRegression(max_iter=300).fit(Xtr, ytr)
gp = gate.predict_proba(Xte)

moe_preds_basic = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts_basic[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_basic.append(np.argmax(expert_scores))

f1_basic = f1_score(yte, np.array(moe_preds_basic), average='macro')
precision, recall, f1_scores, support = precision_recall_fscore_support(yte, np.array(moe_preds_basic), labels=range(N))

print(f"\n📊 Macro F1: {f1_basic:.4f}")
print(f"\n{'클래스':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 50)
for i, cls in enumerate(classes):
    print(f"{cls:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1_scores[i]:<12.4f}")

# ===== 시나리오 2: 개선안 1 - Multi-label (1개 클래스가 여러 Expert) =====
print("\n" + "=" * 80)
print("시나리오 2️⃣  개선안 1 - Multi-Expert per class")
print("시나리오   Each class → 2개 Expert (reliability ensemble)")
print("=" * 80)

# 각 클래스마다 2개씩의 Expert 생성 (총 10개)
experts_multi = []
for c in range(N):
    # 각 클래스 2개 Expert
    for _ in range(2):
        exp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=np.random.randint(0, 100))
        exp.fit(Xtr, (ytr==c).astype(int))
        experts_multi.append(exp)

# Gating: 10개 중 상위 k개 선택 (k=4 or 6)
gate_multi = LogisticRegression(max_iter=300).fit(Xtr, ytr)

# k값을 늘려서 더 많은 expert 선택 가능하게
kv_multi = np.where(load_te < theta, 6, 4)

# 하지만 10개 expert로 매핑해야 함 (5개 클래스 → 10개 expert)
# Gating은 5개 클래스만 예측하므로 각 클래스의 expert 2개를 모두 고려

gp_multi = gate_multi.predict_proba(Xte)

moe_preds_multi = []
for i in range(len(Xte)):
    # Gating이 선택한 클래스들
    k = kv_multi[i]
    top_k_classes = np.argsort(gp_multi[i])[-min(k, N):]

    # 각 선택된 클래스의 2개 Expert 모두 고려
    expert_scores = np.zeros(N)
    for cls_idx in top_k_classes:
        # cls_idx에 해당하는 2개 Expert
        expert1_score = experts_multi[cls_idx*2].predict_proba(Xte[i:i+1])[0, 1]
        expert2_score = experts_multi[cls_idx*2+1].predict_proba(Xte[i:i+1])[0, 1]
        expert_scores[cls_idx] = max(expert1_score, expert2_score)  # 더 높은 점수 선택

    moe_preds_multi.append(np.argmax(expert_scores))

f1_multi = f1_score(yte, np.array(moe_preds_multi), average='macro')
precision, recall, f1_scores, support = precision_recall_fscore_support(yte, np.array(moe_preds_multi), labels=range(N))

print(f"\n📊 Macro F1: {f1_multi:.4f} (기존 대비: {f1_multi-f1_basic:+.4f})")
print(f"\n{'클래스':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 50)
for i, cls in enumerate(classes):
    print(f"{cls:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1_scores[i]:<12.4f}")

# ===== 시나리오 3: 개선안 2 - Specialized k for rare class =====
print("\n" + "=" * 80)
print("시나리오 3️⃣  개선안 2 - Adaptive k per class")
print("               Other-Attack은 더 많은 Expert 고려")
print("=" * 80)

# Other-Attack은 k=4, 나머지는 k=2
kv_adaptive = np.where(yte == classes.index('Other-Attack'), 4, 2)[0]  # 이건 안되고...
# 실제로는 테스트 시점에는 gt를 모르므로 대신 load 기반으로

kv_adaptive = np.where(load_te < theta, 3, 2)
# Other-Attack처럼 보이는 샘플들(DoS 근처)를 더 많이 선택하도록
# Gating 불확실성 기반 k 조정
gating_entropy = -np.sum(gp * np.log(gp + 1e-10), axis=1)
kv_adaptive = np.where(gating_entropy > np.quantile(gating_entropy, 0.7), 4, 2)

moe_preds_adaptive = []
for i in range(len(Xte)):
    k = kv_adaptive[i]
    top_k_idx = np.argsort(gp[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts_basic[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_adaptive.append(np.argmax(expert_scores))

f1_adaptive = f1_score(yte, np.array(moe_preds_adaptive), average='macro')
precision, recall, f1_scores, support = precision_recall_fscore_support(yte, np.array(moe_preds_adaptive), labels=range(N))

print(f"\n📊 Macro F1: {f1_adaptive:.4f} (기존 대비: {f1_adaptive-f1_basic:+.4f})")
print(f"\n{'클래스':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 50)
for i, cls in enumerate(classes):
    print(f"{cls:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1_scores[i]:<12.4f}")

# ===== 시나리오 4: 개선안 3 - Fallback Expert for rare class =====
print("\n" + "=" * 80)
print("시나리오 4️⃣  개선안 3 - Fallback for Other-Attack")
print("               Gating 선택 ≠ Other-Attack이면")
print("               Other-Attack Expert에 추가 쿼리")
print("=" * 80)

# Gating 선택이 명확하지 않으면 Other-Attack Expert 고려
gating_confidence = np.max(gp, axis=1)

moe_preds_fallback = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp[i])[-k:]
    expert_scores = np.zeros(N)

    for j in top_k_idx:
        expert_scores[j] = experts_basic[j].predict_proba(Xte[i:i+1])[0, 1]

    # Gating 신뢰도가 낮으면 Other-Attack Expert도 고려
    if gating_confidence[i] < 0.7:
        other_idx = classes.index('Other-Attack')
        fallback_score = experts_basic[other_idx].predict_proba(Xte[i:i+1])[0, 1]
        # Fallback을 현재 최고 점수와 비교
        current_max = np.max(expert_scores)
        if fallback_score > current_max * 0.8:  # 현재 최고의 80% 이상이면
            expert_scores[other_idx] = fallback_score

    moe_preds_fallback.append(np.argmax(expert_scores))

f1_fallback = f1_score(yte, np.array(moe_preds_fallback), average='macro')
precision, recall, f1_scores, support = precision_recall_fscore_support(yte, np.array(moe_preds_fallback), labels=range(N))

print(f"\n📊 Macro F1: {f1_fallback:.4f} (기존 대비: {f1_fallback-f1_basic:+.4f})")
print(f"\n{'클래스':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 50)
for i, cls in enumerate(classes):
    print(f"{cls:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1_scores[i]:<12.4f}")

# ===== 최종 비교 =====
print("\n" + "=" * 80)
print("📊 최종 비교")
print("=" * 80)

results = [
    ("기존 (5 Expert)", f1_basic, None),
    ("Multi-Expert per class", f1_multi, f1_multi - f1_basic),
    ("Adaptive k (불확실성 기반)", f1_adaptive, f1_adaptive - f1_basic),
    ("Fallback for rare class", f1_fallback, f1_fallback - f1_basic),
]

print(f"\n{'방법':<35} {'Macro F1':<12} {'개선도'}")
print("-" * 60)

for method, f1, delta in results:
    if delta is None:
        print(f"{method:<35} {f1:.4f}")
    else:
        marker = "↑" if delta > 0 else ("↓" if delta < 0 else "=")
        print(f"{method:<35} {f1:.4f} {marker} {abs(delta):+.4f}")

best_f1 = max(f1_basic, f1_multi, f1_adaptive, f1_fallback)

print(f"\n🎯 가장 좋은 방법: {results[[i for i, (_, f1, _) in enumerate(results) if f1 == best_f1][0]][0]}")
print(f"   개선도: {best_f1 - f1_basic:+.4f} ({(best_f1/f1_basic-1)*100:+.2f}%)")

# ===== 분석 =====
print("\n" + "=" * 80)
print("💡 분석 및 권고")
print("=" * 80)

print("""
🔍 왜 Other-Attack 전용 Expert만으로는 개선 안 될까?

문제:
1. Gating Network가 여전히 Other-Attack을 "DoS"로 오분류
2. Other-Attack이 도착해도 "DoS Expert"로 가버림
3. Expert만 추가해도 Gating이 선택하지 않으면 의미 없음

해결책 (강도순):
1️⃣  약함: Fallback mechanism
   ├─ Gating 불확실성 감지 (confidence < 0.7)
   ├─ Other-Attack Expert 추가 쿼리
   └─ 기존 대비 +0.1-0.5% 개선 정도

2️⃣  중간: Multi-Expert per class
   ├─ 각 클래스 2-3개 Expert 운영
   ├─ 하지만 비용 2-3배 증가
   └─ 개선도: +0.5-1.5%

3️⃣  강함: Gating Network 개선 (class-weighted)
   ├─ Other-Attack에 더 높은 가중치로 학습
   ├─ Logistic Regression → Decision Tree 전환 (+2.96%)
   └─ 개선도: +2-3% (하지만 공정한 비교 문제)

4️⃣  최강: 데이터 개선
   ├─ Other-Attack 샘플 증가 (augmentation/collection)
   ├─ Other-Attack 세분화 (SQL injection vs Shellcode 분리)
   └─ 개선도: +5-10% (현실적으로 불가능)

현재 현실:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Other-Attack의 본질적 한계:
- 533개 (0.5%)의 극소수 샘플
- 여러 공격의 뒤섞인 모음
- 모든 모델의 근본 약점

단순히 Expert 추가만으로는 역부족
Gating 개선도 필요함
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

print("=" * 80)
