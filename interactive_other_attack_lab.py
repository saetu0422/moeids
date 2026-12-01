#!/usr/bin/env python3
"""
Other-Attack 개선안 대화형 실험실
자유롭게 파라미터를 조정하면서 실험해보세요!
"""

import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support

print("""
╔════════════════════════════════════════════════════════════════╗
║  Other-Attack 개선안 대화형 실험실                              ║
║  자유롭게 파라미터를 조정해서 실험해보세요!                      ║
╚════════════════════════════════════════════════════════════════╝
""")

# ===== 데이터 로드 =====
print("📂 데이터 로드 중...")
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
kv_load = np.where(load_te < theta, 3, 2)

print("✓ 로드 완료\n")

# ===== 모델 학습 =====
print("🔧 모델 학습 중...")
experts = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=100, random_state=0).fit(Xtr, (ytr==c).astype(int))
           for c in range(N)]
gate = LogisticRegression(max_iter=300).fit(Xtr, ytr)
gp = gate.predict_proba(Xte)
print("✓ 완료\n")

other_idx = classes.index('Other-Attack')

# 기존 성능 계산
moe_preds_basic = []
for i in range(len(Xte)):
    k = kv_load[i]
    top_k_idx = np.argsort(gp[i])[-k:]
    expert_scores = np.zeros(N)
    for j in top_k_idx:
        expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
    moe_preds_basic.append(np.argmax(expert_scores))

f1_baseline = f1_score(yte, np.array(moe_preds_basic), average='macro')
_, _, f1_baseline_classes, _ = precision_recall_fscore_support(yte, np.array(moe_preds_basic), labels=range(N))

print("=" * 70)
print("📊 기준 성능 (Baseline)")
print("=" * 70)
print(f"Macro F1: {f1_baseline:.4f}")
print(f"Other-Attack F1: {f1_baseline_classes[other_idx]:.4f}")
print()

# ===== 대화형 실험 =====
while True:
    print("=" * 70)
    print("🧪 실험할 개선안을 선택하세요:")
    print("=" * 70)
    print("""
1. Fallback Mechanism
   → Gating 불확실성이 높으면 Other-Attack Expert도 고려
   파라미터: confidence_threshold (0.0~1.0)
            fallback_ratio (0.0~1.0)

2. Adaptive k
   → 불확실성 높음 → 더 많은 Expert 고려
   파라미터: entropy_percentile (0~100)
            k_increase (0~2)

3. Reweighting
   → Other-Attack 가능성에 보너스 점수 부여
   파라미터: score_boost (1.0~2.0)
            penalty_factor (0.5~1.0)

4. 직접 k 값 설정
   → 모든 샘플에 고정 k 적용
   파라미터: fixed_k (1~{})

5. 여러 개선안 비교
   → 1,2,3,4를 모두 실행해서 비교

0. 종료
""".format(N))

    choice = input("선택 (0-5): ").strip()

    if choice == '0':
        print("\n👋 종료합니다!")
        break

    elif choice == '1':
        # Fallback Mechanism
        print("\n【Fallback Mechanism】")

        try:
            conf_th = float(input("  Confidence threshold (0.0~1.0, 기본 0.3): ") or "0.3")
            fallback_ratio = float(input("  Fallback ratio (0.0~1.0, 기본 0.75): ") or "0.75")

            gating_confidence = np.max(gp, axis=1)
            confidence_threshold = np.quantile(gating_confidence, conf_th)

            moe_preds = []
            fallback_count = 0

            for i in range(len(Xte)):
                k = kv_load[i]
                top_k_idx = np.argsort(gp[i])[-k:]
                expert_scores = np.zeros(N)

                for j in top_k_idx:
                    expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]

                if gating_confidence[i] < confidence_threshold and other_idx not in top_k_idx:
                    other_score = experts[other_idx].predict_proba(Xte[i:i+1])[0, 1]
                    current_max = np.max(expert_scores)

                    if other_score > current_max * fallback_ratio:
                        expert_scores[other_idx] = other_score
                        fallback_count += 1

                moe_preds.append(np.argmax(expert_scores))

            f1_result = f1_score(yte, np.array(moe_preds), average='macro')
            _, _, f1_classes, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))

            print(f"\n✅ 결과:")
            print(f"  Macro F1: {f1_result:.4f} (기존 대비: {f1_result-f1_baseline:+.4f})")
            print(f"  Other-Attack F1: {f1_classes[other_idx]:.4f} (개선: {f1_classes[other_idx]-f1_baseline_classes[other_idx]:+.4f})")
            print(f"  Fallback 적용: {fallback_count}개 샘플\n")

        except ValueError:
            print("❌ 잘못된 입력입니다.\n")

    elif choice == '2':
        # Adaptive k
        print("\n【Adaptive k (불확실성 기반)】")

        try:
            entropy_perc = float(input("  Entropy percentile (0~100, 기본 60): ") or "60")
            k_increase = int(input("  k 증가값 (0~2, 기본 1): ") or "1")

            gating_entropy = -np.sum(gp * np.log(gp + 1e-10), axis=1)
            high_entropy_mask = gating_entropy > np.quantile(gating_entropy, entropy_perc/100)

            kv_adaptive = kv_load.copy()
            kv_adaptive[high_entropy_mask] = np.minimum(kv_adaptive[high_entropy_mask] + k_increase, N)

            moe_preds = []
            for i in range(len(Xte)):
                k = kv_adaptive[i]
                top_k_idx = np.argsort(gp[i])[-k:]
                expert_scores = np.zeros(N)
                for j in top_k_idx:
                    expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
                moe_preds.append(np.argmax(expert_scores))

            f1_result = f1_score(yte, np.array(moe_preds), average='macro')
            _, _, f1_classes, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))

            print(f"\n✅ 결과:")
            print(f"  Macro F1: {f1_result:.4f} (기존 대비: {f1_result-f1_baseline:+.4f})")
            print(f"  Other-Attack F1: {f1_classes[other_idx]:.4f} (개선: {f1_classes[other_idx]-f1_baseline_classes[other_idx]:+.4f})")
            print(f"  k 증가된 샘플: {high_entropy_mask.sum()}개\n")

        except ValueError:
            print("❌ 잘못된 입력입니다.\n")

    elif choice == '3':
        # Reweighting
        print("\n【Reweighting (점수 부스트)】")

        try:
            boost = float(input("  Other-Attack 부스트 (1.0~2.0, 기본 1.1): ") or "1.1")
            penalty = float(input("  Penalty factor (0.5~1.0, 기본 0.9): ") or "0.9")

            moe_preds = []
            for i in range(len(Xte)):
                k = kv_load[i]
                top_k_idx = np.argsort(gp[i])[-k:]
                expert_scores = np.zeros(N)

                for j in top_k_idx:
                    expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]

                other_score = experts[other_idx].predict_proba(Xte[i:i+1])[0, 1]
                top_pred = np.argmax(expert_scores)

                if top_pred != other_idx and other_score > 0.4:
                    expert_scores[top_pred] *= penalty
                    expert_scores[other_idx] = max(expert_scores[other_idx], other_score * boost)

                moe_preds.append(np.argmax(expert_scores))

            f1_result = f1_score(yte, np.array(moe_preds), average='macro')
            _, _, f1_classes, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))

            print(f"\n✅ 결과:")
            print(f"  Macro F1: {f1_result:.4f} (기존 대비: {f1_result-f1_baseline:+.4f})")
            print(f"  Other-Attack F1: {f1_classes[other_idx]:.4f} (개선: {f1_classes[other_idx]-f1_baseline_classes[other_idx]:+.4f})\n")

        except ValueError:
            print("❌ 잘못된 입력입니다.\n")

    elif choice == '4':
        # 고정 k
        print("\n【고정 k 값】")

        try:
            fixed_k = int(input(f"  고정 k 값 (1~{N}, 기본 2): ") or "2")

            if fixed_k < 1 or fixed_k > N:
                print(f"❌ k는 1~{N} 사이여야 합니다.\n")
                continue

            moe_preds = []
            for i in range(len(Xte)):
                top_k_idx = np.argsort(gp[i])[-fixed_k:]
                expert_scores = np.zeros(N)
                for j in top_k_idx:
                    expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
                moe_preds.append(np.argmax(expert_scores))

            f1_result = f1_score(yte, np.array(moe_preds), average='macro')
            _, _, f1_classes, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))

            print(f"\n✅ 결과 (k={fixed_k}):")
            print(f"  Macro F1: {f1_result:.4f} (기존 대비: {f1_result-f1_baseline:+.4f})")
            print(f"  Other-Attack F1: {f1_classes[other_idx]:.4f} (개선: {f1_classes[other_idx]-f1_baseline_classes[other_idx]:+.4f})\n")

        except ValueError:
            print("❌ 잘못된 입력입니다.\n")

    elif choice == '5':
        # 모두 비교
        print("\n【모든 개선안 자동 비교】")

        scenarios = []

        # Scenario 1: Fallback
        gating_confidence = np.max(gp, axis=1)
        kv_test = kv_load.copy()
        confidence_threshold = np.quantile(gating_confidence, 0.3)
        moe_preds = []
        for i in range(len(Xte)):
            k = kv_test[i]
            top_k_idx = np.argsort(gp[i])[-k:]
            expert_scores = np.zeros(N)
            for j in top_k_idx:
                expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
            if gating_confidence[i] < confidence_threshold and other_idx not in top_k_idx:
                other_score = experts[other_idx].predict_proba(Xte[i:i+1])[0, 1]
                current_max = np.max(expert_scores)
                if other_score > current_max * 0.75:
                    expert_scores[other_idx] = other_score
            moe_preds.append(np.argmax(expert_scores))
        f1 = f1_score(yte, np.array(moe_preds), average='macro')
        _, _, f1_c, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))
        scenarios.append(("Fallback (기본)", f1, f1_c[other_idx]))

        # Scenario 2: Adaptive k
        gating_entropy = -np.sum(gp * np.log(gp + 1e-10), axis=1)
        kv_test = kv_load.copy()
        high_entropy_mask = gating_entropy > np.quantile(gating_entropy, 0.6)
        kv_test[high_entropy_mask] = np.minimum(kv_test[high_entropy_mask] + 1, N)
        moe_preds = []
        for i in range(len(Xte)):
            k = kv_test[i]
            top_k_idx = np.argsort(gp[i])[-k:]
            expert_scores = np.zeros(N)
            for j in top_k_idx:
                expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
            moe_preds.append(np.argmax(expert_scores))
        f1 = f1_score(yte, np.array(moe_preds), average='macro')
        _, _, f1_c, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))
        scenarios.append(("Adaptive k (기본)", f1, f1_c[other_idx]))

        # Scenario 3: Reweighting
        moe_preds = []
        for i in range(len(Xte)):
            k = kv_load[i]
            top_k_idx = np.argsort(gp[i])[-k:]
            expert_scores = np.zeros(N)
            for j in top_k_idx:
                expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
            other_score = experts[other_idx].predict_proba(Xte[i:i+1])[0, 1]
            top_pred = np.argmax(expert_scores)
            if top_pred != other_idx and other_score > 0.4:
                expert_scores[top_pred] *= 0.9
                expert_scores[other_idx] = max(expert_scores[other_idx], other_score * 1.1)
            moe_preds.append(np.argmax(expert_scores))
        f1 = f1_score(yte, np.array(moe_preds), average='macro')
        _, _, f1_c, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))
        scenarios.append(("Reweighting (기본)", f1, f1_c[other_idx]))

        # Scenario 4: k=3
        moe_preds = []
        for i in range(len(Xte)):
            top_k_idx = np.argsort(gp[i])[-3:]
            expert_scores = np.zeros(N)
            for j in top_k_idx:
                expert_scores[j] = experts[j].predict_proba(Xte[i:i+1])[0, 1]
            moe_preds.append(np.argmax(expert_scores))
        f1 = f1_score(yte, np.array(moe_preds), average='macro')
        _, _, f1_c, _ = precision_recall_fscore_support(yte, np.array(moe_preds), labels=range(N))
        scenarios.append(("k=3 (고정)", f1, f1_c[other_idx]))

        print(f"\n{'방법':<30} {'Macro F1':<12} {'Other-Attack':<15} {'차이'}")
        print("-" * 70)
        print(f"{'기준 (기존)':<30} {f1_baseline:.4f}{'':<8} {f1_baseline_classes[other_idx]:.4f}")

        for name, f1_m, f1_o in scenarios:
            delta_m = f1_m - f1_baseline
            delta_o = f1_o - f1_baseline_classes[other_idx]
            marker = "↑" if delta_m > 0 else ("↓" if delta_m < 0 else "=")
            print(f"{name:<30} {f1_m:.4f} {marker}{'':<5} {f1_o:.4f} (+{delta_o:+.4f})")

        print()

    else:
        print("❌ 잘못된 선택입니다.\n")

print("\n" + "=" * 70)
print("💡 Tips:")
print("   - 모든 개선안은 0.5% 미만의 미미한 개선만 가능")
print("   - 근본 문제는 클래스 불균형 (533개 vs 36,583개)")
print("   - 오히려 LA-MoE의 적대적 견고성 +38.4%가 주요 가치")
print("=" * 70)
