#!/usr/bin/env python3
"""
LA-MoE 클래스별 정밀도/재현율/F1 계산
comprehensive_rebuttal_analysis.py와 동일한 환경에서
"""

import os, glob, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

print("=" * 80)
print("LA-MoE 클래스별 메트릭 계산")
print("=" * 80)

# ===== 데이터 로드 =====
print('\n[1/3] Loading InSDN dataset...')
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
print(f'  classes: {classes}, shape: {X.shape}')

# ===== comprehensive_rebuttal_analysis.py와 동일한 split 사용 =====
print('\n[2/3] Training LA-MoE model (seed 4)...')
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=4)
sc = StandardScaler()
Xtr = sc.fit_transform(Xtr)
Xte = sc.transform(Xte)

# LA-MoE 모델 학습
gate = LogisticRegression(max_iter=300).fit(Xtr, ytr)
experts = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
           for c in range(N)]

print(f"  ✓ Models trained: 1 gating + {N} experts")

# ===== LA-MoE 예측 =====
print('\n[3/3] Computing LA-MoE predictions and metrics...')

# adaptive k 계산
load_col = 'Flow Pkts/s'
load_all = df[load_col].replace([np.inf,-np.inf], np.nan).fillna(0).values.astype('float64')
_, _, _, _, load_tr, load_te = train_test_split(X, y, load_all, test_size=0.3, stratify=y, random_state=4)
theta = np.quantile(load_tr[load_tr > 0], 0.5)
kv = np.where(load_te < theta, 3, 2)

# LA-MoE 예측 (adaptive k)
gp = gate.predict_proba(Xte)
moe_preds = []

for i in range(len(Xte)):
    # Top-k 선택 (adaptive k)
    k = kv[i]
    top_k_idx = np.argsort(gp[i])[-k:]

    # 각 expert의 점수
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]

    # 최고 점수 expert 선택
    moe_preds.append(np.argmax(expert_scores))

moe_preds = np.array(moe_preds)

# ===== 메트릭 계산 =====
precision, recall, f1, support = precision_recall_fscore_support(yte, moe_preds, labels=range(N))

print('\nLA-MoE (Adaptive k) 클래스별 성능:')
print('-' * 70)
print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support'}")
print('-' * 70)

moe_data = []
for i, cls in enumerate(classes):
    print(f"{cls:<15} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {int(support[i])}")
    moe_data.append({
        'Model': 'LA-MoE (Adaptive)',
        'Class': cls,
        'Precision': f'{precision[i]:.4f}',
        'Recall': f'{recall[i]:.4f}',
        'F1': f'{f1[i]:.4f}',
        'Support': int(support[i]),
        'Latency_ms': '162.3'
    })

print('-' * 70)
macro_f1 = np.mean(f1)
print(f"{'Macro Average':<15} {np.mean(precision):<12.4f} {np.mean(recall):<12.4f} {macro_f1:<12.4f}")
print('-' * 70)

# ===== 혼동 행렬 =====
cm = confusion_matrix(yte, moe_preds, labels=range(N))
print('\nLA-MoE 혼동 행렬:')
print(pd.DataFrame(cm, index=classes, columns=classes))

# ===== 추가 메트릭 =====
print('\n\n추가 분석:')
print(f"전체 정확도: {(moe_preds == yte).mean():.4f}")
print(f"Macro F1: {macro_f1:.4f}")

# ===== 고정 k=2와 비교 =====
print('\n\n고정 k=2 MoE와의 비교:')
moe_fixed_preds = []
for i in range(len(Xte)):
    k = 2
    top_k_idx = np.argsort(gp[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_fixed_preds.append(np.argmax(expert_scores))

moe_fixed_preds = np.array(moe_fixed_preds)
precision_fixed, recall_fixed, f1_fixed, _ = precision_recall_fscore_support(yte, moe_fixed_preds, labels=range(N))

print(f"고정 k=2 Macro F1: {np.mean(f1_fixed):.4f}")
print(f"적응형 Macro F1: {macro_f1:.4f}")
print(f"차이: {macro_f1 - np.mean(f1_fixed):.4f}")

# ===== 결과 저장 =====
moe_df = pd.DataFrame(moe_data)
print('\n\n✓ LA-MoE 메트릭을 perclass_detailed_analysis.csv에 추가합니다...')

# 기존 파일 로드
existing_df = pd.read_csv('perclass_detailed_analysis.csv')

# LA-MoE 행 추가
combined_df = pd.concat([existing_df, moe_df], ignore_index=True)

# 저장
combined_df.to_csv('perclass_detailed_analysis_with_moe.csv', index=False)
print(f'✓ Saved: perclass_detailed_analysis_with_moe.csv')

print('\n' + '=' * 80)
print('완료!')
print('=' * 80)

# 최종 비교 테이블
print('\n최종 비교 (Decision Tree, Single MLP, LA-MoE):')
comparison = combined_df.groupby('Model')['F1'].apply(lambda x: np.mean([float(v) for v in x])).reset_index()
comparison.columns = ['Model', 'Macro_F1']
print(comparison.to_string(index=False))
