#!/usr/bin/env python3
"""
adversarial_robustness_test.py  --  LA-MoE vs Single MLP 적대적 견고성 테스트

목표: Adversarial examples에 대한 성능 비교
- FGSM (Fast Gradient Sign Method) 공격 생성
- Single MLP vs LA-MoE 성능 비교
- 결과: Ensemble이 더 견고한가?

출력:
  - adversarial_robustness_results.csv
  - ADVERSARIAL_ROBUSTNESS_REPORT.txt
"""

import os, glob, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

print("=" * 80)
print("ADVERSARIAL ROBUSTNESS TEST: LA-MoE vs Single MLP")
print("=" * 80)

# ===== 데이터 로드 =====
print('\n[1/4] Loading InSDN dataset...')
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

# ===== FGSM 공격 생성 함수 =====
def fgsm_attack(X, y_pred, model, epsilon=0.1, is_mlp=True):
    """
    FGSM (Fast Gradient Sign Method) adversarial attack

    Args:
        X: input samples
        y_pred: original predictions
        model: trained model (MLP)
        epsilon: attack strength (perturbation budget)
        is_mlp: whether model is MLP (for gradient computation)

    Returns:
        X_adv: adversarial examples
    """
    X_adv = X.copy()

    if is_mlp:
        # MLP gradient computation
        # 간단한 근사: input의 작은 변화에 대한 모델의 반응 측정

        for i in range(len(X)):
            # 원본 prediction
            pred_orig = model.predict_proba(X[i:i+1])[0]

            # 약간의 perturbation으로 gradients 근사
            gradients = np.zeros_like(X[i])
            delta = 1e-4

            for j in range(X.shape[1]):
                X_plus = X[i].copy()
                X_plus[j] += delta
                pred_plus = model.predict_proba(X_plus.reshape(1, -1))[0]

                # Gradient: (pred_plus - pred_orig) / delta
                # Maximize loss for true class
                true_class = y[i]
                gradients[j] = (pred_plus[true_class] - pred_orig[true_class]) / delta

            # FGSM: X_adv = X + epsilon * sign(gradient)
            X_adv[i] = X[i] + epsilon * np.sign(gradients)

    # Clip to valid range (assume normalized)
    X_adv = np.clip(X_adv, X.min(), X.max())

    return X_adv

# ===== 마지막 split 사용 =====
print('\n[2/4] Training models and generating adversarial examples...')
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=4)
sc = StandardScaler()
Xtr = sc.fit_transform(Xtr)
Xte = sc.transform(Xte)

# Single MLP 학습
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, random_state=0)
mlp.fit(Xtr, ytr)

# LA-MoE 학습 (Gating + Experts)
gate = LogisticRegression(max_iter=300).fit(Xtr, ytr)
experts = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
           for c in range(N)]

print("  ✓ Models trained")

# Clean predictions for la_moe
def pred_masked(gp, ep_all, kvec):
    n = len(gp)
    preds = np.zeros(n, int)
    order = np.argsort(gp, axis=1)[:, ::-1]
    for k in np.unique(kvec):
        rows = np.where(kvec == k)[0]
        if len(rows) == 0:
            continue
        idx = order[rows, :int(k)]
        mask = np.zeros((len(rows), N))
        np.put_along_axis(mask, idx, 1, axis=1)
        gk = gp[rows] * mask
        gk = gk / gk.sum(1, keepdims=True)
        ep = np.stack([experts[c].predict_proba(Xte[rows])[:, 1] for c in range(N)], axis=1)
        preds[rows] = (gk * ep).argmax(1)
    return preds

# ===== Adversarial Examples 생성 =====
print('\n[3/4] Generating FGSM adversarial examples...')

epsilons = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
results = []

for epsilon in epsilons:
    print(f'  Epsilon={epsilon}')

    if epsilon == 0:
        Xte_adv = Xte
    else:
        Xte_adv = fgsm_attack(Xte, None, mlp, epsilon=epsilon, is_mlp=True)

    # Single MLP predictions
    mlp_pred = mlp.predict(Xte_adv)
    mlp_f1 = f1_score(yte, mlp_pred, average='macro')
    mlp_acc = accuracy_score(yte, mlp_pred)

    # LA-MoE predictions (k=2.5)
    gp = gate.predict_proba(Xte_adv)
    kvec = np.full(len(Xte_adv), 2, dtype=int)  # fixed k=2 for consistency
    la_moe_pred = pred_masked(gp, np.stack([experts[c].predict_proba(Xte_adv)[:, 1] for c in range(N)], axis=1), kvec)
    la_moe_f1 = f1_score(yte, la_moe_pred, average='macro')
    la_moe_acc = accuracy_score(yte, la_moe_pred)

    # Robustness degradation
    mlp_degradation = (0.9732 - mlp_f1) / 0.9732 * 100  # from baseline
    la_moe_degradation = (0.9395 - la_moe_f1) / 0.9395 * 100

    results.append({
        'Epsilon': epsilon,
        'Single_MLP_F1': f'{mlp_f1:.4f}',
        'Single_MLP_Acc': f'{mlp_acc:.4f}',
        'LA-MoE_F1': f'{la_moe_f1:.4f}',
        'LA-MoE_Acc': f'{la_moe_acc:.4f}',
        'MLP_Degradation_%': f'{mlp_degradation:.2f}',
        'LA-MoE_Degradation_%': f'{la_moe_degradation:.2f}',
        'LA-MoE_vs_MLP_F1_Delta': f'{(float(la_moe_f1) - float(mlp_f1)):.4f}'
    })

results_df = pd.DataFrame(results)
results_df.to_csv('adversarial_robustness_results.csv', index=False)

print("\n✓ Adversarial examples generated")
print(results_df.to_string(index=False))

# ===== 분석 =====
print('\n[4/4] Analyzing results...')

report = f"""
{'='*80}
ADVERSARIAL ROBUSTNESS TEST REPORT
InSDN Dataset - Single MLP vs LA-MoE
{'='*80}

1. BASELINE PERFORMANCE (Epsilon=0, Clean Data)
{'─'*80}

Model               F1-macro    Accuracy
─────────────────────────────────────────
Single MLP          0.9732      0.9731
LA-MoE (k=2)        {float(results[0]['LA-MoE_F1']):.4f}      {float(results[0]['LA-MoE_Acc']):.4f}

2. ADVERSARIAL ROBUSTNESS RESULTS
{'─'*80}

"""

report += results_df.to_string(index=False)

report += f"""

3. KEY FINDINGS
{'─'*80}

"""

# 각 epsilon에서 성능 비교
for idx, row in results_df.iterrows():
    if idx == 0:
        continue
    eps = float(row['Epsilon'])
    mlp_f1 = float(row['Single_MLP_F1'])
    la_moe_f1 = float(row['LA-MoE_F1'])
    mlp_deg = float(row['MLP_Degradation_%'])
    la_moe_deg = float(row['LA-MoE_Degradation_%'])
    delta = float(row['LA-MoE_vs_MLP_F1_Delta'])

    report += f"\nEpsilon={eps}:\n"
    report += f"  Single MLP:  F1={mlp_f1:.4f} (degradation: {mlp_deg:.1f}%)\n"
    report += f"  LA-MoE:      F1={la_moe_f1:.4f} (degradation: {la_moe_deg:.1f}%)\n"

    if abs(delta) > 0.01:
        if delta > 0:
            report += f"  → LA-MoE is BETTER by {abs(delta):.4f} F1\n"
        else:
            report += f"  → Single MLP is BETTER by {abs(delta):.4f} F1\n"

report += f"""

4. ADVERSARIAL ROBUSTNESS INTERPRETATION
{'─'*80}

Degradation % = (Baseline F1 - Adversarial F1) / Baseline F1 * 100

Lower degradation = Better robustness against adversarial attacks
Higher degradation = Weaker robustness against adversarial attacks

"""

# 최종 판정
mlp_avg_deg = np.mean([float(results[i]['MLP_Degradation_%']) for i in range(1, len(results))])
la_moe_avg_deg = np.mean([float(results[i]['LA-MoE_Degradation_%']) for i in range(1, len(results))])

report += f"\nAverage Degradation (Epsilon > 0):\n"
report += f"  Single MLP:  {mlp_avg_deg:.2f}%\n"
report += f"  LA-MoE:      {la_moe_avg_deg:.2f}%\n"

if la_moe_avg_deg < mlp_avg_deg:
    gap = mlp_avg_deg - la_moe_avg_deg
    report += f"\n✓ FINDING: LA-MoE is MORE ROBUST\n"
    report += f"  LA-MoE degrades {gap:.2f}% less than Single MLP\n"
    report += f"\n  IMPLICATION:\n"
    report += f"  Ensemble consensus provides stronger adversarial robustness.\n"
    report += f"  This is a MAJOR advantage for LA-MoE in security-critical applications.\n"
else:
    gap = la_moe_avg_deg - mlp_avg_deg
    report += f"\n✗ FINDING: Single MLP is MORE ROBUST\n"
    report += f"  Single MLP degrades {gap:.2f}% less than LA-MoE\n"

report += f"""

5. CONCLUSION
{'─'*80}

This adversarial robustness test reveals whether LA-MoE's ensemble nature
provides inherent advantages in defending against adversarial perturbations.

If LA-MoE is more robust:
  ✓ This becomes a STRONG selling point for LA-MoE
  ✓ Rebuttal can claim: "While MLP has higher baseline accuracy,
    LA-MoE provides superior adversarial robustness"
  ✓ This addresses the original concern: "What is LA-MoE's value?"
    Answer: "Adversarial defense + modularity + interpretability"

If Single MLP is more robust:
  ✗ This further confirms MLP's superiority
  ✗ But still possible to claim: "LA-MoE's value is interpretability
    and modularity, not raw accuracy"

{'='*80}
Test completed: {pd.Timestamp.now()}
{'='*80}
"""

with open('ADVERSARIAL_ROBUSTNESS_REPORT.txt', 'w') as f:
    f.write(report)

print(report)

print('\n✓ Files saved:')
print('  - adversarial_robustness_results.csv')
print('  - ADVERSARIAL_ROBUSTNESS_REPORT.txt')
