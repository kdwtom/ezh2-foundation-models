"""
Cardiomyocyte EZH2 ChIP-seq Direct Validation
===============================================
1순위: WT Stg5 EZH2 peak → DNABERT-2 직접 검증
2순위: WT vs KO EZH2 binding 변화 분석

이전 H3K27me3 간접 검증(AUROC 0.697)보다 강력한 direct validation.
"""

import os
import sys
import argparse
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
    """BED/narrowPeak 로드"""
    df = pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2],
                     names=['chrom', 'start', 'end'], comment='#', on_bad_lines='skip')
    df['start'] = pd.to_numeric(df['start'], errors='coerce')
    df['end'] = pd.to_numeric(df['end'], errors='coerce')
    df = df.dropna().astype({'start': int, 'end': int})
    # 표준 chromosome만
    valid_chroms = [f'chr{i}' for i in range(1, 23)] + ['chrX', 'chrY']
    df = df[df['chrom'].isin(valid_chroms)]
    print(f"   {os.path.basename(path)}: {len(df):,} peaks")
    return df


def find_file(directory, patterns):
    """여러 패턴으로 파일 찾기"""
    for pattern in patterns:
        matches = glob.glob(os.path.join(directory, pattern))
        if matches:
            return sorted(matches)[0]
    return None


def extract_peak_sequences(peak_df, ref_genome, seq_len, max_n=5000):
    """Peak center ± half_len 서열 추출"""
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


def generate_random_sequences(ref_genome, seq_len, n):
    """랜덤 genomic 서열 (GC matching 없음)"""
    chroms = [f'chr{i}' for i in range(1, 23)]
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


def calc_gc(seq):
    """서열의 GC content 계산"""
    seq = seq.upper()
    gc = (seq.count('G') + seq.count('C')) / len(seq)
    return gc


def generate_gc_matched_random(ref_genome, seq_len, target_seqs, n_per_target=1, tolerance=0.02):
    """GC-decile matched random 서열 생성
    각 target 서열의 GC content에 ±tolerance 범위 내의 random 서열을 찾음
    """
    chroms = [f'chr{i}' for i in range(1, 23)]
    target_gcs = [calc_gc(s) for s in target_seqs]

    # GC를 10개 decile bin으로 나누기
    bin_edges = np.quantile(target_gcs, np.linspace(0, 1, 11))
    target_bins = np.digitize(target_gcs, bin_edges[1:-1])  # 0~9

    # 각 bin별 필요한 개수
    bin_counts = np.bincount(target_bins, minlength=10)

    # 대량의 후보 생성 후 bin별 매칭
    print(f"   Generating GC-matched random (tolerance per decile)...")
    n_candidates = len(target_seqs) * 10
    candidates = []
    attempts = 0
    while len(candidates) < n_candidates and attempts < n_candidates * 20:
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
            candidates.append({'chrom': chrom, 'start': pos, 'end': pos + seq_len,
                             'sequence': seq, 'gc': calc_gc(seq)})
        attempts += 1

    if not candidates:
        print("   ⚠️ No candidates generated, falling back to unmatched random")
        return generate_random_sequences(ref_genome, seq_len, len(target_seqs))

    df_cand = pd.DataFrame(candidates)
    cand_bins = np.digitize(df_cand['gc'].values, bin_edges[1:-1])

    # 각 bin에서 필요한 수만큼 샘플링
    selected = []
    for b in range(10):
        needed = int(bin_counts[b])
        if needed == 0:
            continue
        mask = cand_bins == b
        available = df_cand[mask]
        if len(available) == 0:
            continue
        sampled = available.sample(n=min(needed, len(available)), random_state=42)
        selected.append(sampled)

    if not selected:
        print("   ⚠️ GC matching failed, falling back to unmatched random")
        return generate_random_sequences(ref_genome, seq_len, len(target_seqs))

    df_matched = pd.concat(selected, ignore_index=True)
    df_matched = df_matched.drop(columns=['gc'])
    print(f"   GC-matched random: {len(df_matched):,} seqs (target: {len(target_seqs):,})")
    return df_matched


def find_overlapping_peaks(peaks_a, peaks_b):
    """peaks_a 중 peaks_b와 겹치는 peak index"""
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
    print("=" * 60)
    print("Cardiomyocyte EZH2 ChIP-seq Direct Validation")
    print("=" * 60)
    os.makedirs(args.output_dir, exist_ok=True)

    val_dir = args.val_dir

    # ============================================================
    # 1. 파일 찾기
    # ============================================================
    print("\n📂 Searching for EZH2 peak files...")

    # Explicit override 확인
    wt_files = getattr(args, '_wt_override', None)
    ko_files = getattr(args, '_ko_override', None)

    # WT 자동 탐색 (override 없으면)
    if not wt_files:
        for pattern in ["*WT*stg5*EZH2*sorted*narrowPeak", "*WT*stg5*EZH2*narrowPeak",
                        "*WT*stg5*EZH2*Peak", "*WT*EZH2*sorted*narrowPeak"]:
            matches = glob.glob(os.path.join(val_dir, pattern))
            if matches:
                wt_files = sorted(matches)
                break

    if not wt_files:
        # 수동 파일명 시도
        for name in ["WT_stg5_EZH2.1e-2_peaks.sorted.narrowPeak",
                     "WT_stg5_EZH2.1e-2_peaks.narrowPeak"]:
            path = os.path.join(val_dir, name)
            if os.path.exists(path):
                wt_files = [path]
                break

    # KO: 명시적으로 --ko_files가 지정된 경우만 사용 (자동 탐색 안 함)
    # Stg5는 KO가 없으므로 자동 탐색하면 Stg4 KO를 잘못 사용하게 됨

    if not wt_files:
        # 단일 파일 시도
        for pattern in ["*WT*stg5*EZH2*"]:
            matches = [f for f in glob.glob(os.path.join(val_dir, pattern))
                       if f.endswith(('.narrowPeak', '.broadPeak', '.bed'))]
            if matches:
                wt_files = sorted(matches)
                break

    # KO EZH2 (Stg4 또는 Stg1)
    ko_files = []
    for pattern in ["*KO*EZH2*sorted*narrowPeak", "*KO*EZH2*narrowPeak",
                    "*KO*EZH2*Peak"]:
        matches = glob.glob(os.path.join(val_dir, pattern))
        if matches:
            ko_files = sorted(matches)
            break

    print(f"   WT EZH2 files found: {len(wt_files)}")
    for f in wt_files:
        print(f"      {os.path.basename(f)}")
    print(f"   KO EZH2 files found: {len(ko_files)}")
    for f in ko_files:
        print(f"      {os.path.basename(f)}")

    if not wt_files:
        # 사용자 지정 파일명 시도
        manual_names = [
            "WT_stg5_EZH2.1e-2_peaks.sorted.narrowPeak",
            "WT_stg5_EZH2.1e-2_peaks.narrowPeak",
        ]
        for name in manual_names:
            path = os.path.join(val_dir, name)
            if os.path.exists(path):
                wt_files = [path]
                print(f"   Found manually: {name}")
                break

    if not wt_files:
        print("❌ No WT EZH2 peak files found!")
        print(f"   Searched in: {val_dir}")
        print(f"   Available files:")
        for f in sorted(os.listdir(val_dir)):
            print(f"      {f}")
        sys.exit(1)

    # ============================================================
    # 2. Peak 로드 및 merge
    # ============================================================
    print("\n📊 Loading peaks...")

    # WT 로드 (1개 파일이면 merge 불필요)
    wt_dfs = [load_bed(f) for f in wt_files]
    if len(wt_dfs) == 1:
        wt_peaks = wt_dfs[0].reset_index(drop=True)
        print(f"   WT EZH2: {len(wt_peaks):,} peaks (single file, no merge)")
    else:
        # 여러 replicate → merge
        wt_all = pd.concat(wt_dfs, ignore_index=True).sort_values(['chrom', 'start'])
        print(f"   WT EZH2 total (before merge): {len(wt_all):,}")
        merged_wt = []
        for chrom in sorted(wt_all['chrom'].unique()):
            chr_peaks = wt_all[wt_all['chrom'] == chrom].sort_values('start')
            current_start = None
            current_end = None
            for _, row in chr_peaks.iterrows():
                if current_start is None:
                    current_start = row['start']
                    current_end = row['end']
                elif row['start'] <= current_end:
                    current_end = max(current_end, row['end'])
                else:
                    merged_wt.append({'chrom': chrom, 'start': current_start, 'end': current_end})
                    current_start = row['start']
                    current_end = row['end']
            if current_start is not None:
                merged_wt.append({'chrom': chrom, 'start': current_start, 'end': current_end})
        wt_peaks = pd.DataFrame(merged_wt)
        print(f"   WT EZH2 merged: {len(wt_peaks):,} peaks")

    # KO 로드 및 merge (2 reps → merge)
    ko_peaks = None
    if ko_files:
        ko_dfs = [load_bed(f) for f in ko_files]
        if len(ko_dfs) == 1:
            ko_peaks = ko_dfs[0].reset_index(drop=True)
            print(f"   KO EZH2: {len(ko_peaks):,} peaks (single file, no merge)")
        else:
            ko_all = pd.concat(ko_dfs, ignore_index=True).sort_values(['chrom', 'start'])
            print(f"   KO EZH2 total (before merge): {len(ko_all):,}")
            merged_ko = []
            for chrom in sorted(ko_all['chrom'].unique()):
                chr_peaks = ko_all[ko_all['chrom'] == chrom].sort_values('start')
                current_start = None
                current_end = None
                for _, row in chr_peaks.iterrows():
                    if current_start is None:
                        current_start = row['start']
                        current_end = row['end']
                    elif row['start'] <= current_end:
                        current_end = max(current_end, row['end'])
                    else:
                        merged_ko.append({'chrom': chrom, 'start': current_start, 'end': current_end})
                        current_start = row['start']
                        current_end = row['end']
                if current_start is not None:
                    merged_ko.append({'chrom': chrom, 'start': current_start, 'end': current_end})
            ko_peaks = pd.DataFrame(merged_ko)
            print(f"   KO EZH2 merged: {len(ko_peaks):,} peaks")

    # ============================================================
    # 3. 서열 추출
    # ============================================================
    print(f"\n🧬 Extracting {args.seq_len}bp sequences...")
    ref_genome = Fasta(HG38_FASTA, as_raw=True)

    max_per_group = 3000

    # WT EZH2 peaks
    df_wt = extract_peak_sequences(wt_peaks, ref_genome, args.seq_len, max_per_group)
    df_wt['group'] = 'WT_EZH2'
    print(f"   WT EZH2 seqs: {len(df_wt):,}")

    # Random (unmatched)
    n_random = len(df_wt)
    df_random = generate_random_sequences(ref_genome, args.seq_len, n_random)
    df_random['group'] = 'Random'
    print(f"   Random (unmatched) seqs: {len(df_random):,}")

    # Random (GC-matched)
    df_gc_random = generate_gc_matched_random(
        ref_genome, args.seq_len, df_wt['sequence'].tolist()
    )
    df_gc_random['group'] = 'GC_Random'

    # KO-specific groups (있으면)
    df_ko_only = pd.DataFrame()
    df_wt_only = pd.DataFrame()
    if ko_peaks is not None and len(ko_peaks) > 0:
        # WT peak 중 KO에서 사라진 것 vs 유지된 것
        ko_overlap_idx = find_overlapping_peaks(wt_peaks, ko_peaks)
        wt_maintained = wt_peaks[wt_peaks.index.isin(ko_overlap_idx)]  # WT∩KO
        wt_lost = wt_peaks[~wt_peaks.index.isin(ko_overlap_idx)]       # WT only

        # KO에서 새로 나타난 peak
        wt_overlap_idx = find_overlapping_peaks(ko_peaks, wt_peaks)
        ko_novel = ko_peaks[~ko_peaks.index.isin(wt_overlap_idx)]

        print(f"\n   EZH2 binding changes after EZH1 KO:")
        print(f"   WT maintained (WT∩KO): {len(wt_maintained):,}")
        print(f"   WT lost (WT only):     {len(wt_lost):,}")
        print(f"   KO novel:              {len(ko_novel):,}")

        if len(wt_lost) > 0:
            df_wt_only = extract_peak_sequences(wt_lost, ref_genome, args.seq_len, max_per_group)
            df_wt_only['group'] = 'WT_only'
        if len(ko_novel) > 0:
            df_ko_only = extract_peak_sequences(ko_novel, ref_genome, args.seq_len, max_per_group)
            df_ko_only['group'] = 'KO_novel'

    # 전체 합치기
    dfs = [df_wt, df_random, df_gc_random]
    if len(df_wt_only) > 0:
        dfs.append(df_wt_only)
    if len(df_ko_only) > 0:
        dfs.append(df_ko_only)
    df_all = pd.concat(dfs, ignore_index=True)

    # ============================================================
    # 4. DNABERT-2 추론
    # ============================================================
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
    df_all['dnabert2_prob'] = predict_probs(
        df_all['sequence'].tolist(), tokenizer, model, device, args.seq_len
    )

    # ============================================================
    # 5. 결과 분석
    # ============================================================
    print(f"\n{'='*60}")
    print("📈 Results")
    print(f"{'='*60}")

    for group in df_all['group'].unique():
        probs = df_all[df_all['group'] == group]['dnabert2_prob']
        print(f"   {group:>15s}: mean={probs.mean():.4f}, median={probs.median():.4f}, "
              f"std={probs.std():.4f}, n={len(probs)}")

    # Binary comparisons
    wt_probs = df_all[df_all['group'] == 'WT_EZH2']['dnabert2_prob'].values
    rand_probs = df_all[df_all['group'] == 'Random']['dnabert2_prob'].values
    gc_rand_probs = df_all[df_all['group'] == 'GC_Random']['dnabert2_prob'].values

    # WT vs Random (unmatched)
    y_true = np.array([1] * len(wt_probs) + [0] * len(rand_probs))
    y_score = np.concatenate([wt_probs, rand_probs])
    auroc = roc_auc_score(y_true, y_score)
    auprc = average_precision_score(y_true, y_score)
    stat, pval = stats.mannwhitneyu(wt_probs, rand_probs, alternative='greater')

    print(f"\n   WT EZH2 vs Random (unmatched):")
    print(f"   AUROC: {auroc:.4f}, AUPRC: {auprc:.4f}, p={pval:.2e}")

    # WT vs GC-matched Random
    y_true_gc = np.array([1] * len(wt_probs) + [0] * len(gc_rand_probs))
    y_score_gc = np.concatenate([wt_probs, gc_rand_probs])
    auroc_gc = roc_auc_score(y_true_gc, y_score_gc)
    auprc_gc = average_precision_score(y_true_gc, y_score_gc)
    stat_gc, pval_gc = stats.mannwhitneyu(wt_probs, gc_rand_probs, alternative='greater')

    print(f"\n   WT EZH2 vs GC-matched Random:")
    print(f"   AUROC: {auroc_gc:.4f}, AUPRC: {auprc_gc:.4f}, p={pval_gc:.2e}")

    # ============================================================
    # 6. Plots
    # ============================================================

    # --- Plot A: Main validation (WT EZH2 vs Random) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (a) Violin/box
    ax = axes[0]
    groups_to_plot = ['WT_EZH2', 'GC_Random', 'Random']
    colors = ['#E74C3C', '#F39C12', '#95A5A6']
    if len(df_wt_only) > 0:
        groups_to_plot.insert(1, 'WT_only')
        colors.insert(1, '#3498DB')
    if len(df_ko_only) > 0:
        groups_to_plot.insert(-1, 'KO_novel')
        colors.insert(-1, '#2ECC71')

    for i, (grp, col) in enumerate(zip(groups_to_plot, colors)):
        data = df_all[df_all['group'] == grp]['dnabert2_prob'].values
        if len(data) == 0:
            continue
        vp = ax.violinplot(data, positions=[i], showmeans=True, showmedians=True)
        for body in vp['bodies']:
            body.set_facecolor(col)
            body.set_alpha(0.6)
        vp['cmeans'].set_color('black')
        vp['cmedians'].set_color(col)

    labels = []
    for grp in groups_to_plot:
        if grp == 'WT_EZH2':
            labels.append('WT EZH2\npeak')
        elif grp == 'WT_only':
            labels.append('WT only\n(lost in KO)')
        elif grp == 'KO_novel':
            labels.append('KO novel')
        elif grp == 'GC_Random':
            labels.append('GC-matched\nRandom')
        else:
            labels.append('Random')

    ax.set_xticks(range(len(groups_to_plot)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('DNABERT-2 EZH2 Peak Probability', fontsize=11)
    ax.set_title('(a) EZH2-Peak Score by Group', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # (b) ROC — both curves
    ax2 = axes[1]
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ax2.plot(fpr, tpr, color='steelblue', linewidth=2,
            label=f'vs Random\n(AUROC={auroc:.3f})')
    fpr_gc, tpr_gc, _ = roc_curve(y_true_gc, y_score_gc)
    ax2.plot(fpr_gc, tpr_gc, color='#E67E22', linewidth=2,
            label=f'vs GC-matched\n(AUROC={auroc_gc:.3f})')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax2.set_xlabel('False Positive Rate', fontsize=11)
    ax2.set_ylabel('True Positive Rate', fontsize=11)
    ax2.set_title('(b) ROC Curve', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # (c) Histogram — all 3
    ax3 = axes[2]
    bins = np.linspace(0, 1, 51)
    ax3.hist(wt_probs, bins=bins, alpha=0.5, color='#E74C3C', density=True,
            label=f'WT EZH2 (n={len(wt_probs)})', edgecolor='white')
    ax3.hist(gc_rand_probs, bins=bins, alpha=0.5, color='#F39C12', density=True,
            label=f'GC-matched (n={len(gc_rand_probs)})', edgecolor='white')
    ax3.hist(rand_probs, bins=bins, alpha=0.4, color='#95A5A6', density=True,
            label=f'Random (n={len(rand_probs)})', edgecolor='white')
    ax3.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    ax3.set_xlabel('DNABERT-2 EZH2 Peak Probability', fontsize=11)
    ax3.set_ylabel('Density', fontsize=11)
    ax3.set_title('(c) Score Distribution', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    label = f"_{args.label}" if args.label else ""
    stage_str = args.label.upper() if args.label else "WT Stg5"

    plt.suptitle(f'EZH2 ChIP-seq Direct Validation (Cardiomyocyte {stage_str})',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig_path = os.path.join(args.output_dir, f"ezh2_direct_validation{label}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Main plot saved: {fig_path}")

    # --- Plot B: KO comparison (있으면) ---
    if ko_peaks is not None and (len(df_wt_only) > 0 or len(df_ko_only) > 0):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ax = axes[0]
        plot_groups = []
        plot_colors = []
        if len(df_wt_only) > 0:
            plot_groups.append(('WT maintained\n(WT∩KO)', df_all[df_all['group'] == 'WT_EZH2']['dnabert2_prob'].values, '#E74C3C'))
            plot_groups.append(('WT lost\n(WT only)', df_wt_only['dnabert2_prob'].values if 'dnabert2_prob' in df_wt_only else np.array([]), '#3498DB'))
        if len(df_ko_only) > 0:
            plot_groups.append(('KO novel', df_ko_only['dnabert2_prob'].values if 'dnabert2_prob' in df_ko_only else np.array([]), '#2ECC71'))
        plot_groups.append(('Random', rand_probs, '#95A5A6'))

        for i, (label, data, col) in enumerate(plot_groups):
            if len(data) == 0:
                continue
            vp = ax.violinplot(data, positions=[i], showmeans=True, showmedians=True)
            for body in vp['bodies']:
                body.set_facecolor(col)
                body.set_alpha(0.6)

        ax.set_xticks(range(len(plot_groups)))
        ax.set_xticklabels([g[0] for g in plot_groups], fontsize=9)
        ax.set_ylabel('DNABERT-2 EZH2 Peak Probability', fontsize=11)
        ax.set_title('(a) EZH2 Binding Changes After EZH1 KO', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # (b) Summary stats
        ax2 = axes[1]
        summary = []
        for label, data, col in plot_groups:
            if len(data) > 0:
                summary.append({'Group': label.replace('\n', ' '), 'Mean': data.mean(),
                              'Median': np.median(data), 'N': len(data)})
        df_summary = pd.DataFrame(summary)
        ax2.barh(range(len(df_summary)), df_summary['Mean'],
                color=[g[2] for g in plot_groups if len(g[1]) > 0], alpha=0.7)
        ax2.set_yticks(range(len(df_summary)))
        ax2.set_yticklabels(df_summary['Group'], fontsize=9)
        ax2.set_xlabel('Mean DNABERT-2 EZH2 Probability', fontsize=11)
        ax2.set_title('(b) Mean Prediction by Group', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        for i, row in df_summary.iterrows():
            ax2.text(row['Mean'] + 0.01, i, f"{row['Mean']:.3f} (n={row['N']})",
                    va='center', fontsize=8)

        plt.suptitle(f'EZH2 Binding Changes: WT vs EZH1 KO ({stage_str})',
                    fontsize=13, fontweight='bold')
        plt.tight_layout()
        fig_path2 = os.path.join(args.output_dir, f"ezh2_ko_comparison{label}.png")
        plt.savefig(fig_path2, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📊 KO comparison plot saved: {fig_path2}")

    # Save metrics
    metrics = {
        'AUROC_vs_Random': auroc,
        'AUPRC_vs_Random': auprc,
        'p_value_vs_Random': pval,
        'AUROC_vs_GC_Random': auroc_gc,
        'AUPRC_vs_GC_Random': auprc_gc,
        'p_value_vs_GC_Random': pval_gc,
        'n_WT_EZH2': len(wt_probs),
        'n_Random': len(rand_probs),
        'n_GC_Random': len(gc_rand_probs),
        'WT_EZH2_mean_prob': wt_probs.mean(),
        'Random_mean_prob': rand_probs.mean(),
        'GC_Random_mean_prob': gc_rand_probs.mean(),
    }
    pd.DataFrame([metrics]).to_csv(
        os.path.join(args.output_dir, f"ezh2_direct_validation_metrics{label}.csv"), index=False
    )

    # Save data
    df_all.drop(columns=['sequence']).to_csv(
        os.path.join(args.output_dir, f"ezh2_direct_validation_data{label}.csv"), index=False
    )

    print(f"\n{'='*60}")
    print(f"✅ Done! AUROC = {auroc:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_dir",
                        default="/home/dongwookim/COGS181/data/cardiomyocyte_validation")
    parser.add_argument("--wt_file", default=None,
                        help="Explicit WT EZH2 narrowPeak path (overrides auto-search)")
    parser.add_argument("--ko_files", nargs='*', default=None,
                        help="Explicit KO EZH2 narrowPeak paths")
    parser.add_argument("--model_path",
                        default="/home/dongwookim/COGS181/models/dnabert2_1024_gcdecile/best_model")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--output_dir",
                        default="/home/dongwookim/COGS181/data/processed/benchmark_results")
    parser.add_argument("--label", default="",
                        help="Label for output filenames (e.g., stg5, stg4)")
    args = parser.parse_args()

    # Override file search if explicit paths given
    if args.wt_file:
        args._wt_override = [args.wt_file]
    if args.ko_files:
        args._ko_override = args.ko_files

    main(args)