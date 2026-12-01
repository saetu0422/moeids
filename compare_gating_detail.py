#!/usr/bin/env python3
"""
Gating Network 변경 전/후 상세 비교
실제로 무엇이 어떻게 달라지는지 보기
"""

import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

print("=" * 80)
print("Gating Network 변경 상세 분석")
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

# ===== 모델 학습 =====
print('\n모델 학습 중...')
experts = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
           for c in range(N)]

gate_lr = LogisticRegression(max_iter=300).fit(Xtr, ytr)
gate_dt = DecisionTreeClassifier(max_depth=10, random_state=0).fit(Xtr, ytr)

gp_lr = gate_lr.predict_proba(Xte)
gp_dt = gate_dt.predict_proba(Xte)

print("✓ 완료\n")

# ===== 1. 코드 비교 =====
print("=" * 80)
print("1. 코드 변경 (Gating Network만 변경)")
print("=" * 80)

print("\n기존 코드:")
print("""
from sklearn.linear_model import LogisticRegression

gate = LogisticRegression(max_iter=300).fit(Xtr, ytr)
gp = gate.predict_proba(Xte)
""")

print("\n변경된 코드:")
print("""
from sklearn.tree import DecisionTreeClassifier

gate = DecisionTreeClassifier(max_depth=10, random_state=0).fit(Xtr, ytr)
gp = gate.predict_proba(Xte)
""")

print("\n나머지 코드는 동일합니다 (Expert, Routing 등 모두 같음)")

# ===== 2. Gating 선택 비교 =====
print("\n" + "=" * 80)
print("2. Gating Network가 선택하는 전문가 비교")
print("=" * 80)

# 샘플 10개 비교
print("\n처음 10개 샘플의 Gating 선택:")
print(f"\n{'샘플':<6} {'True':<10} {'LR선택':<20} {'DT선택':<20}")
print("-" * 60)

for i in range(min(10, len(Xte))):
    true_class = classes[yte[i]]

    lr_top2 = np.argsort(gp_lr[i])[-2:][::-1]
    dt_top2 = np.argsort(gp_dt[i])[-2:][::-1]

    lr_choice = f"{classes[lr_top2[0]]} ({gp_lr[i][lr_top2[0]]:.3f})"
    if len(lr_top2) > 1:
        lr_choice += f", {classes[lr_top2[1]]} ({gp_lr[i][lr_top2[1]]:.3f})"

    dt_choice = f"{classes[dt_top2[0]]} ({gp_dt[i][dt_top2[0]]:.3f})"
    if len(dt_top2) > 1:
        dt_choice += f", {classes[dt_top2[1]]} ({gp_dt[i][dt_top2[1]]:.3f})"

    marker = "✓" if true_class == classes[dt_top2[0]] else "✗"
    print(f"{i:<6} {true_class:<10} {lr_choice:<20} {dt_choice:<20} {marker}")

# ===== 3. Gating 정확도 비교 =====
print("\n" + "=" * 80)
print("3. Gating Network 정확도 (클래스별)")
print("=" * 80)

print(f"\n{'Class':<15} {'LR선택정확도':<15} {'DT선택정확도':<15} {'개선도'}")
print("-" * 60)

for cls_idx, cls_name in enumerate(classes):
    mask = yte == cls_idx
    if mask.sum() == 0:
        continue

    lr_correct = (np.argmax(gp_lr[mask], axis=1) == cls_idx).sum()
    dt_correct = (np.argmax(gp_dt[mask], axis=1) == cls_idx).sum()

    lr_acc = lr_correct / mask.sum()
    dt_acc = dt_correct / mask.sum()

    improvement = (dt_acc - lr_acc) * 100
    marker = "↑" if improvement > 0 else "="

    print(f"{cls_name:<15} {lr_acc:.4f} ({lr_correct}/{mask.sum():<6}) {dt_acc:.4f} ({dt_correct}/{mask.sum():<6}) {marker} +{improvement:.1f}%")

# ===== 4. 오분류 비교 =====
print("\n" + "=" * 80)
print("4. 혼동 행렬 비교 (Other-Attack 클래스)")
print("=" * 80)

# LR 기반 예측
moe_preds_lr = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp_lr[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_lr.append(np.argmax(expert_scores))

# DT 기반 예측
moe_preds_dt = []
for i in range(len(Xte)):
    k = kv[i]
    top_k_idx = np.argsort(gp_dt[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_dt.append(np.argmax(expert_scores))

moe_preds_lr = np.array(moe_preds_lr)
moe_preds_dt = np.array(moe_preds_dt)

other_idx = classes.index('Other-Attack')
other_mask = yte == other_idx

print("\n기존 (Logistic Regression):")
cm_lr = confusion_matrix(yte[other_mask], moe_preds_lr[other_mask], labels=range(N))
for i, cls in enumerate(classes):
    if cm_lr[:, i].sum() > 0:
        print(f"  → {cls:15s}: {cm_lr[other_idx, i]:3d}개")

print("\n개선된 (Decision Tree):")
cm_dt = confusion_matrix(yte[other_mask], moe_preds_dt[other_mask], labels=range(N))
for i, cls in enumerate(classes):
    if cm_dt[:, i].sum() > 0:
        print(f"  → {cls:15s}: {cm_dt[other_idx, i]:3d}개")

print("\n변화:")
for i, cls in enumerate(classes):
    if cm_lr[:, i].sum() > 0 or cm_dt[:, i].sum() > 0:
        change = cm_dt[other_idx, i] - cm_lr[other_idx, i]
        marker = "↑" if change > 0 else ("↓" if change < 0 else "=")
        print(f"  {cls:15s}: {cm_lr[other_idx, i]:3d} → {cm_dt[other_idx, i]:3d} ({marker}{abs(change):3d})")

# ===== 5. 최종 결과 비교 =====
print("\n" + "=" * 80)
print("5. 최종 성능 비교")
print("=" * 80)

from sklearn.metrics import f1_score

f1_lr = f1_score(yte, moe_preds_lr, average='macro')
f1_dt = f1_score(yte, moe_preds_dt, average='macro')

print(f"\n기존 (Logistic Regression):  {f1_lr:.4f} F1")
print(f"개선된 (Decision Tree):      {f1_dt:.4f} F1")
print(f"\n개선도: +{(f1_dt - f1_lr)*100:.2f}%")

# ===== 6. 예제: 한 샘플의 전체 과정 =====
print("\n" + "=" * 80)
print("6. 한 샘플의 Routing 과정 상세 (예제)")
print("=" * 80)

sample_idx = 100
print(f"\n샘플 #{sample_idx}:")
print(f"  실제 클래스: {classes[yte[sample_idx]]}")
print(f"  Adaptive k: {kv[sample_idx]}")

print(f"\n【기존: Logistic Regression】")
print(f"  Gating 출력: {[f'{classes[i]} {gp_lr[sample_idx][i]:.4f}' for i in np.argsort(gp_lr[sample_idx])[-2:]]}")
top_k_lr = np.argsort(gp_lr[sample_idx])[-kv[sample_idx]:]
print(f"  선택된 전문가: {[classes[i] for i in top_k_lr]}")
expert_scores_lr = []
for j in top_k_lr:
    score = experts[j].predict_proba(Xte[sample_idx:sample_idx+1])[0, 1]
    expert_scores_lr.append(score)
    print(f"    {classes[j]} Expert 점수: {score:.4f}")
pred_lr = np.argmax(expert_scores_lr)
print(f"  최종 예측: {classes[top_k_lr[pred_lr]]}")
print(f"  정답 여부: {'✓' if top_k_lr[pred_lr] == yte[sample_idx] else '✗'}")

print(f"\n【개선: Decision Tree】")
print(f"  Gating 출력: {[f'{classes[i]} {gp_dt[sample_idx][i]:.4f}' for i in np.argsort(gp_dt[sample_idx])[-2:]]}")
top_k_dt = np.argsort(gp_dt[sample_idx])[-kv[sample_idx]:]
print(f"  선택된 전문가: {[classes[i] for i in top_k_dt]}")
expert_scores_dt = []
for j in top_k_dt:
    score = experts[j].predict_proba(Xte[sample_idx:sample_idx+1])[0, 1]
    expert_scores_dt.append(score)
    print(f"    {classes[j]} Expert 점수: {score:.4f}")
pred_dt = np.argmax(expert_scores_dt)
print(f"  최종 예측: {classes[top_k_dt[pred_dt]]}")
print(f"  정답 여부: {'✓' if top_k_dt[pred_dt] == yte[sample_idx] else '✗'}")

if top_k_lr != top_k_dt or pred_lr != pred_dt:
    print(f"\n  → 이 샘플에서 라우팅이 달라짐!")

print("\n" + "=" * 80)
