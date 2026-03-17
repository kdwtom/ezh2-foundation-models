"""
Cardiomyocyte EZH1 KO 벤치마크
================================
DNABERT-2의 EZH2 peak 예측을 실제 EZH1 KO H3K27me3 데이터로 검증.

Ground Truth:
  - WT에서 H3K27me3가 TSS 근처에 있었는데 KO에서 사라진 유전자
  = EZH1 의존적 타겟 (label=1)

평가:
  - DNABERT-2가 이 유전자들의 TSS를 EZH2/EZH1 peak으로 예측하는지
  - AUROC, AUPRC, Top-k enrichment
"""

import os
import sys
import argparse
import re
import glob
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    confusion_matrix
)
from pyfaidx import Fasta
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# 환경 설정
# ============================================================
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["FLASH_ATTENTION_FORCE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

MODEL_NAME = "zhihan1996/DNABERT-2-117M"
REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
GTF_PATH = "/home/dongwookim/final_SBC/data/common_data/gencode.v46.annotation.gtf.gz.feather"
HG38_FASTA = "/home/dongwookim/final_SBC/data/common_data/hg38.fa"

BATCH_SIZE = 32
TSS_WINDOW = 5000  # TSS ± 5kb


# ============================================================
# Helper functions
# ============================================================
def load_bed(path):
    """BED/broadPeak 로드 (최소 3컬럼: chrom, start, end)"""
    df = pd.read_csv(path, sep='\t', header=None, usecols=[0, 1, 2],
                     names=['chrom', 'start', 'end'],
                     comment='#', on_bad_lines='skip')
    df['start'] = pd.to_numeric(df['start'], errors='coerce')
    df['end'] = pd.to_numeric(df['end'], errors='coerce')
    df = df.dropna().astype({'start': int, 'end': int})
    print(f"   {os.path.basename(path)}: {len(df):,} peaks")
    return df


def load_gene_tss():
    print("🧬 Loading GTF for TSS...")
    if os.path.exists(GTF_PATH):
        df = pd.read_feather(GTF_PATH)
    else:
        url = 'https://storage.googleapis.com/alphagenome/reference/gencode/hg38/gencode.v46.annotation.gtf.gz.feather'
        df = pd.read_feather(url)

    genes = df[df['Feature'].str.lower() == 'gene']
    genes = genes[genes['gene_type'].str.lower() == 'protein_coding']

    res = pd.DataFrame({
        'gene_name': genes['gene_name'].values,
        'chrom':     genes['Chromosome'].values,
        'start':     genes['Start'].astype(int).values,
        'end':       genes['End'].astype(int).values,
        'strand':    genes['Strand'].values,
    }).reset_index(drop=True)
    res['tss'] = np.where(res['strand'] == '+', res['start'], res['end'])
    res = res.drop_duplicates(subset='gene_name', keep='first')
    print(f"   {len(res):,} protein-coding genes")
    return res


def find_genes_with_peak_near_tss(peak_df, tss_df, window=TSS_WINDOW):
    """TSS ± window 내에 peak이 겹치는 유전자 찾기"""
    genes_with_peak = set()
    for chrom in tss_df['chrom'].unique():
        tss_chr = tss_df[tss_df['chrom'] == chrom]
        peak_chr = peak_df[peak_df['chrom'] == chrom]
        if peak_chr.empty:
            continue
        peak_starts = peak_chr['start'].values
        peak_ends = peak_chr['end'].values
        for _, gene in tss_chr.iterrows():
            tss = gene['tss']
            overlaps = (peak_starts < tss + window) & (peak_ends > tss - window)
            if overlaps.any():
                genes_with_peak.add(gene['gene_name'])
    return genes_with_peak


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


# ============================================================
# Main
# ============================================================
def main(args):
    print("🚀 Cardiomyocyte EZH1 KO Benchmark")
    print(f"   Model: {args.model_path}")
    print(f"   Seq len: {args.seq_len}")

    os.makedirs(args.output_dir, exist_ok=True)
    half_len = args.seq_len // 2

    # 1. GTF TSS
    tss_df = load_gene_tss()

    # 2. Ground truth
    print("\n📊 Building ground truth from H3K27me3 peaks...")
    wt_peaks = load_bed(args.wt_h3k27me3)
    ko_peaks = load_bed(args.ko_h3k27me3)

    wt_genes = find_genes_with_peak_near_tss(wt_peaks, tss_df)
    ko_genes = find_genes_with_peak_near_tss(ko_peaks, tss_df)

    # EZH1-dependent targets: WT에 있고 KO에서 사라진 유전자
    ezh1_targets = wt_genes - ko_genes
    # Non-targets: WT에서도 H3K27me3 없는 유전자
    non_targets = set(tss_df['gene_name'].values) - wt_genes
    # Ambiguous: WT, KO 둘 다 있는 유전자 (EZH1 비의존적) → 제외
    ambiguous = wt_genes & ko_genes

    print(f"   WT H3K27me3 near TSS: {len(wt_genes):,} genes")
    print(f"   KO H3K27me3 near TSS: {len(ko_genes):,} genes")
    print(f"   EZH1-dependent targets (WT − KO): {len(ezh1_targets):,} genes")
    print(f"   Non-targets (no WT H3K27me3): {len(non_targets):,} genes")
    print(f"   Ambiguous (WT ∩ KO, excluded): {len(ambiguous):,} genes")

    # 3. TSS 서열 추출
    print("\n🧬 Extracting TSS sequences from hg38...")
    ref_genome = Fasta(HG38_FASTA, as_raw=True)

    eval_genes = []
    for _, row in tss_df.iterrows():
        gname = row['gene_name']
        if gname in ambiguous:
            continue

        label = 1 if gname in ezh1_targets else 0
        # non-target도 전부 포함 (label=0)

        chrom = row['chrom']
        tss = int(row['tss'])
        seq_start = tss - half_len
        seq_end = tss + half_len

        if seq_start < 0:
            continue
        try:
            seq = ref_genome[chrom][seq_start:seq_end].upper()
        except Exception:
            continue
        if len(seq) != args.seq_len or 'N' in seq:
            continue

        eval_genes.append({
            'gene_name': gname,
            'chrom': chrom,
            'tss': tss,
            'label': label,
            'sequence': seq,
        })

    df_eval = pd.DataFrame(eval_genes)
    n_pos = df_eval['label'].sum()
    n_neg = len(df_eval) - n_pos
    print(f"   Evaluation set: {len(df_eval):,} genes ({n_pos} targets, {n_neg} non-targets)")

    if n_pos == 0:
        print("❌ No EZH1 targets found. Check peak files.")
        return

    # 4. DNABERT-2 추론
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
    all_probs = []
    sequences = df_eval['sequence'].tolist()
    for i in range(0, len(sequences), BATCH_SIZE):
        batch = sequences[i:i + BATCH_SIZE]
        inputs = tokenizer(batch, padding="max_length", truncation=True,
                          max_length=args.seq_len, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            all_probs.extend(probs[:, 1].cpu().numpy())

    df_eval['dnabert2_prob'] = all_probs

    # 5. 평가
    y_true = df_eval['label'].values
    y_score = df_eval['dnabert2_prob'].values

    auroc = roc_auc_score(y_true, y_score)
    auprc = average_precision_score(y_true, y_score)
    baseline = y_true.mean()

    print(f"\n{'='*60}")
    print(f"📈 Benchmark Results")
    print(f"{'='*60}")
    print(f"   AUROC:    {auroc:.4f}")
    print(f"   AUPRC:    {auprc:.4f}")
    print(f"   Baseline: {baseline:.4f} ({n_pos} / {len(df_eval)})")
    print(f"{'='*60}")

    # 6. CSV 저장
    csv_path = os.path.join(args.output_dir, "cardio_benchmark_data.csv")
    df_eval.drop(columns=['sequence']).to_csv(csv_path, index=False)

    metrics = pd.DataFrame([{
        'AUROC': auroc, 'AUPRC': auprc, 'Baseline': baseline,
        'N_targets': n_pos, 'N_non_targets': n_neg
    }])
    metrics.to_csv(os.path.join(args.output_dir, "cardio_benchmark_metrics.csv"), index=False)

    # 7. ROC + PR curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    fpr, tpr, _ = roc_curve(y_true, y_score)
    axes[0].plot(fpr, tpr, color='steelblue', linewidth=2,
                label=f'DNABERT-2 (AUROC={auroc:.3f})')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title('ROC Curve: EZH1 KO Validation', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    axes[1].plot(rec, prec, color='steelblue', linewidth=2,
                label=f'DNABERT-2 (AUPRC={auprc:.3f})')
    axes[1].axhline(baseline, color='k', linestyle='--', alpha=0.3,
                   label=f'Baseline={baseline:.3f}')
    axes[1].set_xlabel('Recall', fontsize=12)
    axes[1].set_ylabel('Precision', fontsize=12)
    axes[1].set_title('Precision-Recall Curve: EZH1 KO Validation', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(args.output_dir, "cardio_benchmark_roc_pr.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 ROC/PR plot saved: {fig_path}")

    # 8. DNABERT-2 확률 분포 (target vs non-target)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y_score[y_true == 0], bins=50, alpha=0.6, color='steelblue',
           density=True, label=f'Non-target (n={n_neg:,})', edgecolor='white')
    ax.hist(y_score[y_true == 1], bins=50, alpha=0.6, color='salmon',
           density=True, label=f'EZH1-target (n={n_pos:,})', edgecolor='white')
    ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
    ax.set_xlabel('DNABERT-2 EZH2 Peak Probability', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('DNABERT-2 Score Distribution: EZH1 Targets vs Non-targets',
                fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fig_path2 = os.path.join(args.output_dir, "cardio_benchmark_distribution.png")
    plt.savefig(fig_path2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Distribution plot saved: {fig_path2}")

    # 9. Top-k enrichment
    print(f"\n🏆 Top-k Enrichment Analysis:")
    df_eval_sorted = df_eval.sort_values('dnabert2_prob', ascending=False)
    for top_k in [50, 100, 200, 500, 1000]:
        if len(df_eval_sorted) < top_k:
            continue
        top = df_eval_sorted.head(top_k)
        n_true = top['label'].sum()
        expected = baseline * top_k
        enrichment = n_true / expected if expected > 0 else 0
        print(f"   Top {top_k:>5}: {n_true:>4}/{top_k} true targets "
              f"({100 * n_true / top_k:.1f}%, enrichment={enrichment:.2f}x)")

    # 10. 상위 타겟 유전자
    targets_found = df_eval_sorted[df_eval_sorted['label'] == 1].head(20)
    print(f"\n🏆 Top 20 EZH1-target genes by DNABERT-2 probability:")
    print(targets_found[['gene_name', 'chrom', 'tss', 'dnabert2_prob']].to_string(index=False))

    print("\n✅ Benchmark complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wt_h3k27me3", required=True, help="Merged WT H3K27me3 BED")
    parser.add_argument("--ko_h3k27me3", required=True, help="Merged KO H3K27me3 BED")
    parser.add_argument("--model_path", required=True, help="DNABERT-2 fine-tuned model path")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--output_dir", default="./benchmark_results")
    args = parser.parse_args()
    main(args)