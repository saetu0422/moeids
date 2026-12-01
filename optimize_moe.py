#!/usr/bin/env python3
"""
LA-MoE 성능 최적화 실험
여러 Gating Network와 Expert 조합 테스트
"""

import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support

print("=" * 80)
print("LA-MoE 성능 최적화 실험")
print("=" * 80)

# ===== 데이터 로드 =====
print('\n[1/2] Loading InSDN dataset...')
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

# Load threshold
load_col = 'Flow Pkts/s'
load_all = df[load_col].replace([np.inf,-np.inf], np.nan).fillna(0).values.astype('float64')
_, _, _, _, load_tr, load_te = train_test_split(X, y, load_all, test_size=0.3, stratify=y, random_state=4)
theta = np.quantile(load_tr[load_tr > 0], 0.5)
kv = np.where(load_te < theta, 3, 2)

print(f'  Shape: {X.shape}, classes: {classes}')

# ===== Expert 학습 (모든 옵션에서 동일) =====
print('\n[2/2] Training and comparing different Gating Networks...')
print("  → Experts 학습 중... (동일하게 사용)")

experts = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
           for c in range(N)]

results = []

# ===== Option 1: Logistic Regression (기존) =====
print("\n  [Option 1] Logistic Regression (기존)")
gate_lr = LogisticRegression(max_iter=300).fit(Xtr, ytr)
gp_lr = gate_lr.predict_proba(Xte)

moe_preds_lr = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp_lr[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_lr.append(np.argmax(expert_scores))

f1_lr = f1_score(yte, np.array(moe_preds_lr), average='macro')
results.append({'Method': 'LogisticRegression', 'Macro F1': f1_lr})
print(f"    Macro F1: {f1_lr:.4f}")

# ===== Option 2: Decision Tree Gating =====
print("\n  [Option 2] Decision Tree Gating")
gate_dt = DecisionTreeClassifier(max_depth=10, random_state=0).fit(Xtr, ytr)
gp_dt = gate_dt.predict_proba(Xte)

moe_preds_dt = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp_dt[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_dt.append(np.argmax(expert_scores))

f1_dt = f1_score(yte, np.array(moe_preds_dt), average='macro')
results.append({'Method': 'DecisionTree', 'Macro F1': f1_dt})
print(f"    Macro F1: {f1_dt:.4f} (+{(f1_dt-f1_lr)*100:.2f}%)")

# ===== Option 3: Random Forest Gating =====
print("\n  [Option 3] Random Forest Gating")
gate_rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=0).fit(Xtr, ytr)
gp_rf = gate_rf.predict_proba(Xte)

moe_preds_rf = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp_rf[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_rf.append(np.argmax(expert_scores))

f1_rf = f1_score(yte, np.array(moe_preds_rf), average='macro')
results.append({'Method': 'RandomForest', 'Macro F1': f1_rf})
print(f"    Macro F1: {f1_rf:.4f} (+{(f1_rf-f1_lr)*100:.2f}%)")

# ===== Option 4: MLP Gating =====
print("\n  [Option 4] MLP Gating")
gate_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, random_state=0).fit(Xtr, ytr)
gp_mlp = gate_mlp.predict_proba(Xte)

moe_preds_mlp = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp_mlp[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_mlp.append(np.argmax(expert_scores))

f1_mlp = f1_score(yte, np.array(moe_preds_mlp), average='macro')
results.append({'Method': 'MLP', 'Macro F1': f1_mlp})
print(f"    Macro F1: {f1_mlp:.4f} (+{(f1_mlp-f1_lr)*100:.2f}%)")

# ===== Option 5: Larger Expert =====
print("\n  [Option 5] Larger Expert (64 hidden units)")
experts_large = [MLPClassifier(hidden_layer_sizes=(64,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
                 for c in range(N)]

moe_preds_large = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp_rf[i])[-k:]  # 최고 성능의 RF 게이트 사용
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts_large[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_large.append(np.argmax(expert_scores))

f1_large = f1_score(yte, np.array(moe_preds_large), average='macro')
results.append({'Method': 'RF_Gate + Larger_Expert', 'Macro F1': f1_large})
print(f"    Macro F1: {f1_large:.4f} (+{(f1_large-f1_lr)*100:.2f}%)")

# ===== Option 6: Fixed k=3 (더 많은 expert 사용) =====
print("\n  [Option 6] Fixed k=3 (RF Gating, more experts)")
kv_fixed_3 = np.full(len(Xte), 3, dtype=int)

moe_preds_k3 = []
for i in range(len(Xte)):
    k = 3
    top_k_idx = np.argsort(gp_rf[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_k3.append(np.argmax(expert_scores))

f1_k3 = f1_score(yte, np.array(moe_preds_k3), average='macro')
results.append({'Method': 'RF_Gate + k=3', 'Macro F1': f1_k3})
print(f"    Macro F1: {f1_k3:.4f} (+{(f1_k3-f1_lr)*100:.2f}%)")

# ===== 결과 정리 =====
print("\n" + "=" * 80)
print("최적화 결과 요약")
print("=" * 80)

results_df = pd.DataFrame(results).sort_values('Macro F1', ascending=False)
print(results_df.to_string(index=False))

best = results_df.iloc[0]
improvement = best['Macro F1'] - f1_lr

print(f"\n최적 구성: {best['Method']}")
print(f"최고 F1: {best['Macro F1']:.4f}")
print(f"개선도: +{improvement*100:.2f}% (기존 {f1_lr:.4f} → {best['Macro F1']:.4f})")

# ===== 클래스별 비교 (최고 성능) =====
print("\n" + "=" * 80)
print("최고 성능 모델의 클래스별 분석")
print("=" * 80)

if 'RF' in best['Method']:
    best_preds = np.array(moe_preds_rf)
    if 'k=3' in best['Method']:
        best_preds = np.array(moe_preds_k3)
    elif 'Large' in best['Method']:
        best_preds = np.array(moe_preds_large)
else:
    best_preds = np.array(moe_preds_lr)

precision, recall, f1, support = precision_recall_fscore_support(yte, best_preds, labels=range(N))

print(f"\n{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support'}")
print('-' * 70)
for i, cls in enumerate(classes):
    print(f"{cls:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {int(support[i])}")
print('-' * 70)
print(f"{'Macro Average':<15} {np.mean(precision):<12.4f} {np.mean(recall):<12.4f} {np.mean(f1):<12.4f}")

# 특히 Other-Attack 개선 확인
other_idx = classes.index('Other-Attack')
print(f"\nOther-Attack 개선:")
print(f"  기존 (LR):  {0.7271:.4f} F1")
print(f"  최적 ({best['Method']:20s}): {f1[other_idx]:.4f} F1 (+{(f1[other_idx]-0.7271)*100:.2f}%)")

print("\n" + "=" * 80)
