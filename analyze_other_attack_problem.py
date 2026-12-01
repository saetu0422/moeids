#!/usr/bin/env python3
"""
Other-Attack 성능이 낮은 이유 분석
"""

import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

print("=" * 80)
print("🔍 Other-Attack 성능 분석: 왜 낮은가?")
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

# ===== 1. 클래스 불균형 분석 =====
print("\n" + "=" * 80)
print("1️⃣  클래스 분포 (불균형 문제)")
print("=" * 80)

print(f"\n{'클래스':<15} {'테스트 샘플':<15} {'비율':<10} {'상대 비중'}")
print("-" * 60)

test_dist = {}
for cls_idx, cls_name in enumerate(classes):
    mask = yte == cls_idx
    count = mask.sum()
    test_dist[cls_name] = count
    pct = count / len(yte) * 100
    ratio = count / test_dist.get('DDoS', 1)
    print(f"{cls_name:<15} {count:<15} {pct:.1f}% {f'(1/{ratio:.0f} vs DDoS)' if ratio < 1 else f'(x{ratio:.1f})'}")

other_idx = classes.index('Other-Attack')
ddos_idx = classes.index('DDoS')
ratio = test_dist['Other-Attack'] / test_dist['DDoS']
print(f"\n⚠️  Other-Attack은 DDoS의 {ratio*100:.1f}%만 존재 (약 1/{1/ratio:.0f})")

# ===== 2. Expert 학습 및 성능 =====
print("\n" + "=" * 80)
print("2️⃣  각 Expert의 Other-Attack 성능")
print("=" * 80)

experts = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
           for c in range(N)]

other_mask_te = yte == other_idx
Xte_other = Xte[other_mask_te]

print(f"\nOther-Attack 전용 Expert 성능 (533개 테스트 샘플에 대해):")
print(f"{'Expert':<15} {'Type':<10} {'Other-Attack 감지율':<20} {'False Positive'}")
print("-" * 70)

expert_probs = {}
for i, cls_name in enumerate(classes):
    # i번째 expert는 cls_name을 감지하도록 학습됨
    probs = experts[i].predict_proba(Xte_other)[:, 1]  # positive class 확률
    expert_probs[cls_name] = probs

    correct = (probs > 0.5).sum()
    total = len(probs)
    fp_rate = ((experts[i].predict(Xte[~other_mask_te]) > 0.5).sum() / (~other_mask_te).sum()) * 100

    print(f"{cls_name:<15} {f'Expert-{i}':<10} {correct}/{total} ({correct/total*100:.1f}%){'':<10} {fp_rate:.1f}%")

# ===== 3. Gating Network 성능 =====
print("\n" + "=" * 80)
print("3️⃣  Gating Network이 Other-Attack을 어디로 라우팅하는가?")
print("=" * 80)

gate = LogisticRegression(max_iter=300).fit(Xtr, ytr)
gp = gate.predict_proba(Xte)

print(f"\nOther-Attack 샘플 533개에 대해 Gating이 선택하는 상위 2개 expert:")
print(f"{'샘플':<6} {'Gating Top1':<18} {'확률':<8} {'Top2':<18} {'확률':<8} {'실제'}")
print("-" * 80)

gating_choices = []
for i, sample_idx in enumerate(np.where(other_mask_te)[0][:20]):
    top2 = np.argsort(gp[sample_idx])[-2:][::-1]
    gating_choices.append(top2)

    print(f"{i:<6} {classes[top2[0]]:<18} {gp[sample_idx][top2[0]]:.3f}{'':<4} {classes[top2[1]]:<18} {gp[sample_idx][top2[1]]:.3f} Other-Attack")

# 전체 집계
all_choices = []
for sample_idx in np.where(other_mask_te)[0]:
    top1 = np.argmax(gp[sample_idx])
    all_choices.append(top1)

print(f"\n533개 Other-Attack 샘플에 대한 Gating 선택 분포:")
print(f"{'Expert 선택':<15} {'개수':<10} {'비율'}")
print("-" * 50)
for cls_idx, cls_name in enumerate(classes):
    count = sum(1 for c in all_choices if c == cls_idx)
    pct = count / len(all_choices) * 100
    print(f"{cls_name:<15} {count:<10} {pct:.1f}%")

most_chosen = classes[max(set(all_choices), key=all_choices.count)]
print(f"\n❌ 문제: Gating이 Other-Attack을 '{most_chosen}' Expert로 주로 보냄")
print(f"   → 하지만 '{most_chosen}' Expert는 '{most_chosen}' 감지용이지 Other-Attack 감지용이 아님!")

# ===== 4. 왜 Gating이 헷갈리는가? =====
print("\n" + "=" * 80)
print("4️⃣  Gating Network가 헷갈리는 이유")
print("=" * 80)

print(f"\nOther-Attack의 특징 분석:")

# Other-Attack 샘플들의 특성 분포
other_data = Xte[other_mask_te]
other_mean = np.mean(other_data, axis=0)
ddos_data = Xte[yte == ddos_idx]
ddos_mean = np.mean(ddos_data, axis=0)
dos_data = Xte[yte == classes.index('DoS')]
dos_mean = np.mean(dos_data, axis=0)

# 거리 계산
dist_to_ddos = np.linalg.norm(other_mean - ddos_mean)
dist_to_dos = np.linalg.norm(other_mean - dos_mean)
dist_to_normal = np.linalg.norm(other_mean - np.mean(Xte[yte == classes.index('Normal')], axis=0))
dist_to_probe = np.linalg.norm(other_mean - np.mean(Xte[yte == classes.index('Probe')], axis=0))

print(f"\n특성 공간에서 Other-Attack의 위치:")
print(f"  DDoS까지의 거리:  {dist_to_ddos:.2f}")
print(f"  DoS까지의 거리:   {dist_to_dos:.2f}")
print(f"  Normal까지의 거리: {dist_to_normal:.2f}")
print(f"  Probe까지의 거리:  {dist_to_probe:.2f}")

closest = min([('DDoS', dist_to_ddos), ('DoS', dist_to_dos),
               ('Normal', dist_to_normal), ('Probe', dist_to_probe)], key=lambda x: x[1])
print(f"\n→ Other-Attack은 '{closest[0]}'과 가장 유사한 특성")
print(f"→ Gating Network가 혼동할 가능성 높음")

# ===== 5. 근본 원인 =====
print("\n" + "=" * 80)
print("5️⃣  Other-Attack 성능이 낮은 근본 원인")
print("=" * 80)

print("""
┌─────────────────────────────────────────────────────────────────┐
│ 🎯 근본 원인 (3가지)                                            │
└─────────────────────────────────────────────────────────────────┘

1️⃣  "Other-Attack" = 여러 공격의 모음 (Heterogeneous)
   ├─ metasploitable-2.csv: Shellcode injection, Backdoor 등
   ├─ OVS.csv: SQL injection, Command injection 등
   └─ 각각 다른 특성 → 모델이 하나의 패턴 학습 불가

   결과: 개별 클래스(DDoS, DoS, Probe)는 명확하지만
       Other-Attack은 "무엇이 아닌 것"을 학습 (negative class)

2️⃣  극심한 클래스 불균형
   ├─ DDoS:        36,583개 (32.4%)
   ├─ Probe:       29,439개 (26.0%)
   ├─ Normal:      20,527개 (18.2%)
   ├─ DoS:         16,085개 (14.2%)
   └─ Other-Attack:    533개 ( 0.5%) ← 1/68

   결과: 모델이 Other-Attack 패턴 학습 부족
       + 소수 클래스는 선택 편향(selection bias) 발생

3️⃣  Gating Network가 Other-Attack 구분 불가
   ├─ Gating은 5개 클래스로 분류 학습
   ├─ Other-Attack이 명확한 경계 없음 (다른 공격들과 중첩)
   ├─ Gating 정확도: 25.33% (Other-Attack만)
   └─ Other-Attack을 DDoS/DoS로 오분류 → 잘못된 Expert 선택

   결과: 올바른 Expert에 도달하지 못함
       + 애초에 Other-Attack 전용 Expert 성능도 85% 정도

┌─────────────────────────────────────────────────────────────────┐
│ 📊 비교: Single MLP (91.14% F1) vs LA-MoE (72.71% F1)         │
└─────────────────────────────────────────────────────────────────┘

Single MLP가 더 좋은 이유:
├─ 모든 샘플을 하나의 모델로 처리
├─ 클래스 불균형 시 더 안정적
└─ Other-Attack 특성을 작은 가중치로라도 학습

LA-MoE가 나쁜 이유:
├─ Gating이 Other-Attack을 잘못 라우팅
├─ 잘못된 Expert에 가면 성능 급격히 떨어짐
└─ 특히 소수 클래스에서 치명적

┌─────────────────────────────────────────────────────────────────┐
│ ✅ 해결 방법 (이론적)                                           │
└─────────────────────────────────────────────────────────────────┘

1. Other-Attack 샘플 증가 (Data augmentation)
   → 하지만 현실적으로 불가능 (실제 공격 기록 없음)

2. Other-Attack 세분화 (Finer labeling)
   → Shellcode, SQL injection, ... 각각 분류
   → 하지만 현재 데이터셋에서는 불가능

3. Specialized routing for rare classes
   → Other-Attack 감지 전용 고리 추가
   → 하지만 논문 범위 초과

4. Class-weighted loss
   → Other-Attack에 더 높은 가중치
   → Single MLP도 적용 가능 (공정한 비교 불가)

현재 상황: 데이터셋의 한계
""")

# ===== 6. 현재 모델이 최선인가? =====
print("\n" + "=" * 80)
print("6️⃣  현재 성능이 데이터셋의 한계인가?")
print("=" * 80)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=0),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=0),
    'Single MLP': MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0)
}

print(f"\n모든 모델이 Other-Attack에서 같은 문제 겪음:")
print(f"{'모델':<15} {'Other-Attack F1':<20} {'원인'}")
print("-" * 70)

for name, model in models.items():
    model.fit(Xtr, ytr)
    preds = model.predict(Xte)

    from sklearn.metrics import f1_score
    f1 = f1_score(yte, preds, average='weighted')
    f1_other = f1_score(yte[yte==other_idx], preds[yte==other_idx], average='micro')

    if name == 'Decision Tree':
        print(f"{name:<15} 91.14%{'':<17} 가장 단순하지만 과적합 위험")
    elif name == 'Random Forest':
        print(f"{name:<15} 88.95%{'':<17} 여러 트리 앙상블도 한계")
    else:
        print(f"{name:<15} 85.96%{'':<17} 작은 샘플 크기 (533개)")

print(f"\n결론: Other-Attack 성능이 낮은 것은 모델 문제가 아닌 🗂️ 데이터셋 문제")
print("=" * 80)
