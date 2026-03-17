"""
GC Content 분포 비교 시각화
============================
512bp와 1024bp 각각에 대해:
  - Positive vs Negative GC content 히스토그램 오버레이
  - Decile 경계선 표시
  - KS test로 분포 유사성 정량화
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

# ============================================================
# 경로 설정
# ============================================================
BASE_DIR = os.path.join("..", "data", "processed")
OUTPUT_DIR = os.path.join("..", "data", "processed", "gc_plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = {
    512: {
        'pos': os.path.join(BASE_DIR, "seq_512_gcdecile", "positive_512bp.fasta"),
        'neg': os.path.join(BASE_DIR, "seq_512_gcdecile", "gc_decile_negative.fasta"),
        'label': '512bp (GC-Decile)',
    },
    1024: {
        'pos': os.path.join(BASE_DIR, "seq_1024_gcdecile", "positive_1024bp.fasta"),
        'neg': os.path.join(BASE_DIR, "seq_1024_gcdecile", "gc_decile_negative.fasta"),
        'label': '1024bp (GC-Decile)',
    },
}

# 기존 1% bin 매칭 데이터도 있으면 추가 비교
ORIG_512 = {
    'pos': os.path.join(BASE_DIR, "seq_512", "positive.fasta"),
    'neg': os.path.join(BASE_DIR, "seq_512", "gc_matched_negative.fasta"),
    'label': '512bp (1% bin)',
}


def calculate_gc(seq):
    seq = seq.upper()
    gc = seq.count('G') + seq.count('C')
    return gc / len(seq) if len(seq) > 0 else 0.0


def load_gc_from_fasta(fasta_path):
    """FASTA에서 GC 비율 리스트 추출"""
    gc_ratios = []
    with open(fasta_path, "r") as f:
        for line in f:
            if not line.startswith(">"):
                seq = line.strip()
                if len(seq) > 0 and 'N' not in seq.upper():
                    gc_ratios.append(calculate_gc(seq))
    return np.array(gc_ratios)


# ============================================================
# 데이터 로드
# ============================================================
print("📊 GC Content 분포 데이터 로드 중...")

all_data = {}
for seq_len, info in DATASETS.items():
    if os.path.exists(info['pos']) and os.path.exists(info['neg']):
        pos_gc = load_gc_from_fasta(info['pos'])
        neg_gc = load_gc_from_fasta(info['neg'])
        all_data[seq_len] = {'pos': pos_gc, 'neg': neg_gc, 'label': info['label']}
        print(f"   {info['label']}: Pos={len(pos_gc):,}, Neg={len(neg_gc):,}")
    else:
        print(f"   ⚠️  {info['label']}: 파일 없음, 건너뜀")

# 기존 512bp도 로드 (있으면)
if os.path.exists(ORIG_512['pos']) and os.path.exists(ORIG_512['neg']):
    orig_pos = load_gc_from_fasta(ORIG_512['pos'])
    orig_neg = load_gc_from_fasta(ORIG_512['neg'])
    all_data['512_orig'] = {'pos': orig_pos, 'neg': orig_neg, 'label': ORIG_512['label']}
    print(f"   {ORIG_512['label']}: Pos={len(orig_pos):,}, Neg={len(orig_neg):,}")


# ============================================================
# Plot 1: 각 길이별 Positive vs Negative 히스토그램
# ============================================================
n_plots = len(all_data)
if n_plots == 0:
    print("❌ 데이터 없음. 먼저 generate_gc_decile_negatives.py를 실행하세요.")
    exit(1)

fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 5))
if n_plots == 1:
    axes = [axes]

bins = np.linspace(0, 1, 51)  # 2% 간격

for ax, (key, data) in zip(axes, all_data.items()):
    pos_gc = data['pos']
    neg_gc = data['neg']
    label = data['label']

    # 히스토그램
    ax.hist(pos_gc, bins=bins, alpha=0.6, color='steelblue', density=True,
            label=f'Positive (n={len(pos_gc):,})', edgecolor='white', linewidth=0.3)
    ax.hist(neg_gc, bins=bins, alpha=0.6, color='salmon', density=True,
            label=f'Negative (n={len(neg_gc):,})', edgecolor='white', linewidth=0.3)

    # KS test
    ks_stat, ks_pval = stats.ks_2samp(pos_gc, neg_gc)

    # 통계 정보
    ax.set_xlabel('GC Content', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'{label}\n'
                 f'Pos mean={pos_gc.mean():.3f}, Neg mean={neg_gc.mean():.3f}\n'
                 f'KS stat={ks_stat:.4f}, p={ks_pval:.2e}',
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(OUTPUT_DIR, "gc_distribution_comparison.png")
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n📊 Plot 1 저장: {fig_path}")


# ============================================================
# Plot 2: Decile별 비율 비교 (bar chart)
# ============================================================
fig, axes = plt.subplots(1, len([k for k in all_data if k != '512_orig']),
                         figsize=(7 * len([k for k in all_data if k != '512_orig']), 5))
if not isinstance(axes, np.ndarray):
    axes = [axes]

N_DECILES = 10
plot_idx = 0

for key, data in all_data.items():
    if key == '512_orig':
        continue

    pos_gc = data['pos']
    neg_gc = data['neg']
    label = data['label']

    # Decile 경계 (positive 기준)
    bin_edges = np.quantile(pos_gc, np.linspace(0, 1, N_DECILES + 1))
    bin_edges[-1] += 1e-6

    # 각 분위별 비율 계산
    pos_pcts = []
    neg_pcts = []
    for i in range(N_DECILES):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        pos_in = ((pos_gc >= lo) & (pos_gc < hi)).sum()
        neg_in = ((neg_gc >= lo) & (neg_gc < hi)).sum()
        pos_pcts.append(100 * pos_in / len(pos_gc))
        neg_pcts.append(100 * neg_in / len(neg_gc) if len(neg_gc) > 0 else 0)

    ax = axes[plot_idx]
    x = np.arange(N_DECILES)
    width = 0.35
    ax.bar(x - width/2, pos_pcts, width, color='steelblue', alpha=0.8, label='Positive')
    ax.bar(x + width/2, neg_pcts, width, color='salmon', alpha=0.8, label='Negative')

    # Decile 경계값 라벨
    xlabels = [f'{bin_edges[i]:.2f}-\n{bin_edges[i+1]:.2f}' for i in range(N_DECILES)]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7, rotation=45)
    ax.set_xlabel('GC Decile Range', fontsize=11)
    ax.set_ylabel('Percentage (%)', fontsize=11)
    ax.set_title(f'{label}:Pos/Neg raito per decile', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    plot_idx += 1

plt.tight_layout()
fig_path2 = os.path.join(OUTPUT_DIR, "gc_decile_bar_comparison.png")
plt.savefig(fig_path2, dpi=150, bbox_inches='tight')
plt.close()
print(f"📊 Plot 2 저장: {fig_path2}")


# ============================================================
# 숫자 요약
# ============================================================
print(f"\n{'='*60}")
print("📈 GC Content 분포 요약")
print(f"{'='*60}")
for key, data in all_data.items():
    pos_gc = data['pos']
    neg_gc = data['neg']
    ks_stat, ks_pval = stats.ks_2samp(pos_gc, neg_gc)
    print(f"\n  {data['label']}:")
    print(f"    Positive: mean={pos_gc.mean():.4f}, std={pos_gc.std():.4f}, n={len(pos_gc):,}")
    print(f"    Negative: mean={neg_gc.mean():.4f}, std={neg_gc.std():.4f}, n={len(neg_gc):,}")
    print(f"    KS test:  stat={ks_stat:.4f}, p={ks_pval:.2e}")
    print(f"    Mean diff: {abs(pos_gc.mean() - neg_gc.mean()):.4f}")

print(f"\n✅ 완료. 그래프 위치: {OUTPUT_DIR}/")