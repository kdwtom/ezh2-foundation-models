"""
H3K27me3 Peak-Level Benchmark
===============================
TSS가 아니라 H3K27me3 peak 자체의 서열을 DNABERT-2에 넣어서
EZH2 peak 서열과 유사한지 직접 테스트.

3-way 비교:
  1. EZH1-dependent peaks: WT에만 있는 H3K27me3 peak (KO에서 사라짐)
  2. EZH1-independent peaks: WT, KO 둘 다 있는 H3K27me3 peak
  3. Random genomic regions: 대조군

질문: EZH1에 의해 유지되던 H3K27me3 영역이 EZH2 binding 서열 특성을 더 많이 가지는가?
"""

import os
import sys
import argparse
import re
import glob
import random
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from pyfaidx import Fasta
from transformers import AutoTokenizer, AutoModelForSequenceClassification

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["FLASH_ATTENTION_FORCE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

MODEL_NAME = "zhihan1996/DNABERT-2-117M"
REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
HG38_FASTA = "/home/dongwookim/final_SBC/data/common_data/hg38.fa"

BATCH_SIZE = 8
random.seed(42)
np.random.seed(42)


def load_bed(path):
    df = pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2],
                     names=['chrom', 'start', 'end'], comment='#', on_bad_lines='skip')
    df['start'] = pd.to_numeric(df['start'], errors='coerce')
    df['end'] = pd.to_numeric(df['end'], errors='coerce')
    df = df.dropna().astype({'start': int, 'end': int})
    print(f"   {os.path.basename(path)}: {len(df):,} peaks")
    return df


def extract_peak_center_sequences(peak_df, ref_genome, seq_len, max_n=5000):
    """Peak 중심 ± half_len 서열 추출"""
    half = seq_len // 2
    seqs = []
    for _, row in peak_df.iterrows():
        chrom = row['chrom']
        center = (row['start'] + row['end']) // 2
        s, e = center - half, center + half
        if s < 0:
            continue
        try:
            seq = ref_genome[chrom][s:e].upper()
        except Exception:
            continue
        if len(seq) == seq_len and 'N' not in seq:
            seqs.append({'chrom': chrom, 'start': s, 'end': e, 'sequence': seq})
        if len(seqs) >= max_n:
            break
    return pd.DataFrame(seqs)


def generate_random_sequences(ref_genome, seq_len, n, exclude_chroms=None):
    """랜덤 genomic 서열 생성"""
    chroms = [f'chr{i}' for i in range(1, 23)]
    if exclude_chroms:
        chroms = [c for c in chroms if c not in exclude_chroms]

    seqs = []
    attempts = 0
    while len(seqs) < n and attempts < n * 20:
        chrom = random.choice(chroms)
        try:
            chrom_len = len(ref_genome[chrom])
        except Exception:
            attempts += 1
            continue
        pos = random.randint(0, chrom_len - seq_len)
        try:
            seq = ref_genome[chrom][pos:pos + seq_len].upper()
        except Exception:
            attempts += 1
            continue
        if len(seq) == seq_len and 'N' not in seq:
            seqs.append({'chrom': chrom, 'start': pos, 'end': pos + seq_len, 'sequence': seq})
        attempts += 1
    return pd.DataFrame(seqs)


def find_overlapping_peaks(peaks_a, peaks_b, min_overlap=1):
    """peaks_a 중 peaks_b와 겹치는 peak의 index 반환"""
    overlapping_idx = set()
    for chrom in peaks_a['chrom'].unique():
        a_chr = peaks_a[peaks_a['chrom'] == chrom]
        b_chr = peaks_b[peaks_b['chrom'] == chrom]
        if b_chr.empty:
            continue
        b_starts = b_chr['start'].values
        b_ends = b_chr['end'].values
        for idx, row in a_chr.iterrows():
            overlaps = (b_starts < row['end']) & (b_ends > row['start'])
            if overlaps.any():
                overlapping_idx.add(idx)
    return overlapping_idx


def apply_dnabert2_hotfix():
    import transformers.models.auto.auto_factory as auto_factory
    original_register = auto_factory._BaseAutoModelClass.register
    def bypass_register(cls, config_class, model_class, exist_ok=False):
        if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
            model_class.config_class = config_class
        return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)
    auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    for fp in glob.glob(os.path.join(hf_home, "modules", "transformers_modules",
                                     "zhihan1996", "**", "bert_layers.py"), recursive=True):
        with open(fp, "r") as f:
            content = f.read()
        if "flash_attn_qkvpacked_func is None" in content:
            content = content.replace("flash_attn_qkvpacked_func is None", "True")
            with open(fp, "w") as f:
                f.write(content)


def predict_probs(sequences, tokenizer, model, device, seq_len):
    all_probs = []
    for i in range(0, len(sequences), BATCH_SIZE):
        batch = sequences[i:i + BATCH_SIZE]
        inputs = tokenizer(batch, padding="max_length", truncation=True,
                          max_length=seq_len, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            all_probs.extend(probs[:, 1].cpu().numpy())
    return np.array(all_probs)


def main(args):
    print("🚀 H3K27me3 Peak-Level Benchmark")
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load peaks
    print("\n📂 Loading peak files...")
    wt_peaks = load_bed(args.wt_h3k27me3)
    ko_peaks = load_bed(args.ko_h3k27me3)

    # 2. Classify WT peaks: EZH1-dependent vs EZH1-independent
    print("\n📊 Classifying WT peaks...")
    ko_overlap_idx = find_overlapping_peaks(wt_peaks, ko_peaks)
    wt_peaks['in_ko'] = wt_peaks.index.isin(ko_overlap_idx)

    ezh1_dep_peaks = wt_peaks[~wt_peaks['in_ko']].copy()   # WT only (KO에서 사라짐)
    ezh1_indep_peaks = wt_peaks[wt_peaks['in_ko']].copy()   # WT & KO 둘 다

    print(f"   EZH1-dependent (WT only): {len(ezh1_dep_peaks):,} peaks")
    print(f"   EZH1-independent (WT∩KO): {len(ezh1_indep_peaks):,} peaks")

    # 3. Extract sequences
    print(f"\n🧬 Extracting {args.seq_len}bp sequences from hg38...")
    ref_genome = Fasta(HG38_FASTA, as_raw=True)

    max_per_group = 3000
    df_dep = extract_peak_center_sequences(ezh1_dep_peaks, ref_genome, args.seq_len, max_per_group)
    df_dep['group'] = 'EZH1-dependent'

    df_indep = extract_peak_center_sequences(ezh1_indep_peaks, ref_genome, args.seq_len, max_per_group)
    df_indep['group'] = 'EZH1-independent'

    n_random = min(max_per_group, len(df_dep) + len(df_indep))
    df_random = generate_random_sequences(ref_genome, args.seq_len, n_random)
    df_random['group'] = 'Random'

    print(f"   EZH1-dependent seqs: {len(df_dep):,}")
    print(f"   EZH1-independent seqs: {len(df_indep):,}")
    print(f"   Random seqs: {len(df_random):,}")

    df_all = pd.concat([df_dep, df_indep, df_random], ignore_index=True)

    # 4. DNABERT-2 inference
    print("\n🧠 Loading DNABERT-2...")
    apply_dnabert2_hotfix()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path, trust_remote_code=True, num_labels=2
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    print("🔮 Running DNABERT-2 inference...")
    df_all['dnabert2_prob'] = predict_probs(df_all['sequence'].tolist(), tokenizer, model, device, args.seq_len)

    # 5. Results
    print(f"\n{'='*60}")
    print("📈 DNABERT-2 EZH2-Peak Probability by Group")
    print(f"{'='*60}")

    for group in ['EZH1-dependent', 'EZH1-independent', 'Random']:
        probs = df_all[df_all['group'] == group]['dnabert2_prob']
        print(f"   {group:>20s}: mean={probs.mean():.4f}, median={probs.median():.4f}, "
              f"std={probs.std():.4f}, n={len(probs)}")

    # Mann-Whitney U tests
    dep_probs = df_all[df_all['group'] == 'EZH1-dependent']['dnabert2_prob'].values
    indep_probs = df_all[df_all['group'] == 'EZH1-independent']['dnabert2_prob'].values
    rand_probs = df_all[df_all['group'] == 'Random']['dnabert2_prob'].values

    print(f"\n📊 Mann-Whitney U Tests:")
    stat, pval = stats.mannwhitneyu(dep_probs, rand_probs, alternative='greater')
    print(f"   EZH1-dependent vs Random:      U={stat:.0f}, p={pval:.2e}")
    stat2, pval2 = stats.mannwhitneyu(indep_probs, rand_probs, alternative='greater')
    print(f"   EZH1-independent vs Random:    U={stat2:.0f}, p={pval2:.2e}")
    stat3, pval3 = stats.mannwhitneyu(dep_probs, indep_probs, alternative='two-sided')
    print(f"   EZH1-dependent vs independent: U={stat3:.0f}, p={pval3:.2e}")

    # 6. Binary classification: H3K27me3 peaks (dep+indep) vs Random
    print(f"\n📈 Binary Classification: H3K27me3 peaks vs Random")
    y_true_binary = np.array([1] * (len(dep_probs) + len(indep_probs)) + [0] * len(rand_probs))
    y_score_binary = np.concatenate([dep_probs, indep_probs, rand_probs])
    auroc_binary = roc_auc_score(y_true_binary, y_score_binary)
    auprc_binary = average_precision_score(y_true_binary, y_score_binary)
    print(f"   AUROC: {auroc_binary:.4f}")
    print(f"   AUPRC: {auprc_binary:.4f}")

    # 7. Plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (a) Violin plot: 3 groups
    ax = axes[0]
    groups = ['EZH1-dependent', 'EZH1-independent', 'Random']
    colors = ['#E74C3C', '#3498DB', '#95A5A6']
    positions = [0, 1, 2]

    for i, (grp, col) in enumerate(zip(groups, colors)):
        data = df_all[df_all['group'] == grp]['dnabert2_prob'].values
        vp = ax.violinplot(data, positions=[i], showmeans=True, showmedians=True)
        for body in vp['bodies']:
            body.set_facecolor(col)
            body.set_alpha(0.6)
        vp['cmeans'].set_color('black')
        vp['cmedians'].set_color(col)

    ax.set_xticks(positions)
    ax.set_xticklabels(['EZH1-dep\n(WT only)', 'EZH1-indep\n(WT∩KO)', 'Random'],
                       fontsize=10)
    ax.set_ylabel('DNABERT-2 EZH2 Peak Probability', fontsize=11)
    ax.set_title('(a) EZH2-Peak Score by H3K27me3 Group', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # p-value annotations
    y_max = max(dep_probs.max(), indep_probs.max(), rand_probs.max())
    ax.plot([0, 2], [y_max + 0.03, y_max + 0.03], 'k-', linewidth=1)
    ax.text(1, y_max + 0.04, f'p={pval:.1e}', ha='center', fontsize=8)

    # (b) ROC: H3K27me3 vs Random
    ax2 = axes[1]
    fpr, tpr, _ = roc_curve(y_true_binary, y_score_binary)
    ax2.plot(fpr, tpr, color='steelblue', linewidth=2,
            label=f'All H3K27me3 vs Random\n(AUROC={auroc_binary:.3f})')

    # EZH1-dep only vs Random
    y_true_dep = np.array([1] * len(dep_probs) + [0] * len(rand_probs))
    y_score_dep = np.concatenate([dep_probs, rand_probs])
    auroc_dep = roc_auc_score(y_true_dep, y_score_dep)
    fpr_d, tpr_d, _ = roc_curve(y_true_dep, y_score_dep)
    ax2.plot(fpr_d, tpr_d, color='#E74C3C', linewidth=2,
            label=f'EZH1-dep vs Random\n(AUROC={auroc_dep:.3f})')

    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax2.set_xlabel('False Positive Rate', fontsize=11)
    ax2.set_ylabel('True Positive Rate', fontsize=11)
    ax2.set_title('(b) ROC Curve', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # (c) Histogram overlay
    ax3 = axes[2]
    bins = np.linspace(0, 1, 51)
    ax3.hist(dep_probs, bins=bins, alpha=0.5, color='#E74C3C', density=True,
            label=f'EZH1-dep (n={len(dep_probs)})', edgecolor='white')
    ax3.hist(indep_probs, bins=bins, alpha=0.5, color='#3498DB', density=True,
            label=f'EZH1-indep (n={len(indep_probs)})', edgecolor='white')
    ax3.hist(rand_probs, bins=bins, alpha=0.5, color='#95A5A6', density=True,
            label=f'Random (n={len(rand_probs)})', edgecolor='white')
    ax3.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    ax3.set_xlabel('DNABERT-2 EZH2 Peak Probability', fontsize=11)
    ax3.set_ylabel('Density', fontsize=11)
    ax3.set_title('(c) Score Distribution by Group', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    plt.suptitle('H3K27me3 Peak-Level Validation with DNABERT-2',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    fig_path = os.path.join(args.output_dir, "peak_level_benchmark.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Plot saved: {fig_path}")

    # Save data
    df_all.drop(columns=['sequence']).to_csv(
        os.path.join(args.output_dir, "peak_level_benchmark_data.csv"), index=False
    )
    print("✅ Benchmark complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wt_h3k27me3", required=True)
    parser.add_argument("--ko_h3k27me3", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--output_dir", default="./benchmark_results")
    args = parser.parse_args()
    main(args)