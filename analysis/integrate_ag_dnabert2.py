"""
AlphaGenome x DNABERT-2 통합 분석 파이프라인 (v2 — best model)

변경사항 (v1 → v2):
  - 모델: dnabert2_baseline (512bp, 1%bin) → dnabert2_1024_gcdecile (1024bp, decile)
  - SEQ_LEN: 512 → 1024
  - HALF_LEN: 256 → 512

v1에서 82% 유전자가 positive로 예측되던 문제 해결 예상:
  1%bin 모델은 GC-rich TSS 서열을 거의 다 EZH2로 분류함
  GC-decile 모델은 GC shortcut을 제거하여 더 정확한 예측
"""
import os
import sys
import re
import glob
import argparse
import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

# ============================================================
# 환경 설정
# ============================================================
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["FLASH_ATTENTION_FORCE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

# ============================================================
# 설정 (v2: best model 사용)
# ============================================================
DNABERT2_BASE = "zhihan1996/DNABERT-2-117M"
DNABERT2_REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
DNABERT2_MODEL_PATH = "/home/dongwookim/COGS181/models/dnabert2_1024_gcdecile/best_model"

HG38_FASTA = "/home/dongwookim/final_SBC/data/common_data/hg38.fa"
GTF_PATH = "/home/dongwookim/final_SBC/data/common_data/gencode.v46.annotation.gtf.gz.feather"

SEQ_LEN = 1024          # ← 변경: 512 → 1024
HALF_LEN = SEQ_LEN // 2  # TSS ± 512bp
BATCH_SIZE = 8           # ← 변경: 32 → 8 (1024bp OOM 방지)


def load_gene_tss(gtf_path):
    """GTF에서 protein-coding 유전자의 TSS 좌표 로드"""
    print("🧬 Loading GTF for TSS...")
    if os.path.exists(gtf_path):
        df = pd.read_feather(gtf_path)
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
    print(f"   {len(res):,} protein-coding genes loaded.")
    return res


def extract_tss_sequences(gene_names, tss_df, ref_genome):
    """유전자 목록에 대해 TSS ± HALF_LEN 서열 추출"""
    results = []
    for gname in gene_names:
        row = tss_df[tss_df['gene_name'] == gname]
        if row.empty:
            continue
        row = row.iloc[0]
        chrom = row['chrom']
        tss = int(row['tss'])
        seq_start = tss - HALF_LEN
        seq_end = tss + HALF_LEN
        if seq_start < 0:
            continue
        try:
            seq = ref_genome[chrom][seq_start:seq_end].upper()
        except Exception:
            continue
        if len(seq) != SEQ_LEN or 'N' in seq:
            continue
        results.append({
            'gene_name': gname,
            'chrom': chrom,
            'tss': tss,
            'sequence': seq,
        })
    return pd.DataFrame(results)


def apply_dnabert2_hotfix():
    """DNABERT-2 버그 패치"""
    import transformers.models.auto.auto_factory as auto_factory
    original_register = auto_factory._BaseAutoModelClass.register
    def bypass_register(cls, config_class, model_class, exist_ok=False):
        if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
            model_class.config_class = config_class
        return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)
    auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    for file_path in glob.glob(os.path.join(hf_home, "modules", "transformers_modules",
                                            "zhihan1996", "**", "bert_layers.py"), recursive=True):
        with open(file_path, "r") as f:
            content = f.read()
        if "flash_attn_qkvpacked_func is None" in content:
            content = content.replace("flash_attn_qkvpacked_func is None", "True")
            with open(file_path, "w") as f:
                f.write(content)


def load_dnabert2():
    print("🔧 Applying DNABERT-2 hotfix...")
    apply_dnabert2_hotfix()

    print("📦 Loading DNABERT-2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        DNABERT2_BASE, revision=DNABERT2_REVISION, trust_remote_code=True,
    )
    print(f"🧠 Loading fine-tuned DNABERT-2 model from: {DNABERT2_MODEL_PATH}")
    model = AutoModelForSequenceClassification.from_pretrained(
        DNABERT2_MODEL_PATH, trust_remote_code=True, num_labels=2,
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"✅ DNABERT-2 loaded on {device}")
    return tokenizer, model, device


def predict_ezh2_prob(sequences, tokenizer, model, device):
    all_probs = []
    for i in range(0, len(sequences), BATCH_SIZE):
        batch_seqs = sequences[i:i+BATCH_SIZE]
        inputs = tokenizer(
            batch_seqs, padding="max_length", truncation=True,
            max_length=SEQ_LEN, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            all_probs.append(probs[:, 1].cpu().numpy())
    return np.concatenate(all_probs)


def main(cell_name, ranking_dir, output_dir):
    print(f"🚀 Integration analysis for: {cell_name}")
    print(f"   Model: {DNABERT2_MODEL_PATH}")
    print(f"   Seq len: {SEQ_LEN}bp")

    # 1. AlphaGenome gene ranking 로드
    ranking_path = os.path.join(ranking_dir, f"{cell_name}_homerMotif1_gene_ranking.csv")
    if not os.path.exists(ranking_path):
        print(f"❌ Ranking file not found: {ranking_path}")
        sys.exit(1)

    df_rank = pd.read_csv(ranking_path)
    print(f"📊 {len(df_rank)} genes in ranking.")
    df_rank = df_rank.dropna(subset=['RNA_LFC_absmax'])
    print(f"   After NaN filter: {len(df_rank)} genes.")

    # 2. GTF TSS
    tss_df = load_gene_tss(GTF_PATH)

    # 3. hg38 서열 추출
    print("🧬 Loading hg38...")
    ref_genome = Fasta(HG38_FASTA, as_raw=True)
    print(f"🔬 Extracting TSS ± {HALF_LEN}bp sequences...")
    df_seq = extract_tss_sequences(df_rank['Target_Gene'].values, tss_df, ref_genome)
    print(f"   {len(df_seq)} genes with valid {SEQ_LEN}bp TSS sequences.")

    # 4. DNABERT-2 추론
    tokenizer, model, device = load_dnabert2()
    print("🔮 Running DNABERT-2 EZH2 prediction...")
    ezh2_probs = predict_ezh2_prob(df_seq['sequence'].tolist(), tokenizer, model, device)
    df_seq['DNABERT2_EZH2_prob'] = ezh2_probs

    # 5. Merge
    df_merged = df_rank.merge(
        df_seq[['gene_name', 'tss', 'DNABERT2_EZH2_prob']],
        left_on='Target_Gene', right_on='gene_name', how='inner',
    )
    print(f"📊 Merged: {len(df_merged)} genes with both scores.")

    if len(df_merged) < 5:
        print("⚠️  Not enough genes for correlation analysis.")
        df_merged.to_csv(os.path.join(output_dir, f"{cell_name}_integrated.csv"), index=False)
        return

    # 6. 상관분석
    os.makedirs(output_dir, exist_ok=True)
    x = df_merged['RNA_LFC_absmax'].values
    y = df_merged['DNABERT2_EZH2_prob'].values

    r_pearson, p_pearson = stats.pearsonr(x, y)
    r_spearman, p_spearman = stats.spearmanr(x, y)

    print(f"\n{'='*50}")
    print(f"📈 Correlation Results ({cell_name})")
    print(f"{'='*50}")
    print(f"   Pearson  r={r_pearson:.4f}, p={p_pearson:.2e}")
    print(f"   Spearman ρ={r_spearman:.4f}, p={p_spearman:.2e}")

    # 예측 분포 요약
    n_pos = (y > 0.5).sum()
    print(f"   Predicted EZH2+: {n_pos}/{len(y)} ({100*n_pos/len(y):.1f}%)")
    print(f"   Mean prob: {y.mean():.3f}, Median: {np.median(y):.3f}")
    print(f"{'='*50}")

    # 7. CSV 저장
    csv_path = os.path.join(output_dir, f"{cell_name}_integrated.csv")
    df_merged.to_csv(csv_path, index=False)
    print(f"💾 Integrated data saved: {csv_path}")

    # 8. Scatter plot
    has_histone = ('Histone_LFC_mean' in df_merged.columns
                   and df_merged['Histone_LFC_mean'].notna().any()
                   and (df_merged['Histone_LFC_mean'].abs() > 1e-6).any())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # [Left] RNA_LFC vs DNABERT-2
    ax = axes[0]
    ax.scatter(x, y, alpha=0.4, s=20, c='steelblue')
    ax.set_xlabel('AlphaGenome RNA LFC (abs max)', fontsize=12)
    ax.set_ylabel('DNABERT-2 EZH2 Peak Probability', fontsize=12)
    ax.set_title(f'{cell_name}: RNA LFC vs EZH2 Prob\n'
                 f'Pearson r={r_pearson:.3f} (p={p_pearson:.2e})\n'
                 f'Spearman ρ={r_spearman:.3f} (p={p_spearman:.2e})',
                 fontsize=11)
    if len(x) > 2:
        try:
            z = np.polyfit(x, y, 1)
            p_line = np.poly1d(z)
            x_sorted = np.sort(x)
            ax.plot(x_sorted, p_line(x_sorted), 'r--', alpha=0.7, linewidth=1.5)
        except Exception:
            pass
    ax.grid(True, alpha=0.3)

    # [Right] Histone or Distribution
    ax2 = axes[1]
    if has_histone:
        x2 = df_merged['Histone_LFC_mean'].dropna().values
        y2_idx = df_merged['Histone_LFC_mean'].dropna().index
        y2 = df_merged.loc[y2_idx, 'DNABERT2_EZH2_prob'].values
        x2_const = len(x2) < 3 or np.std(x2) == 0
        y2_const = len(y2) < 3 or np.std(y2) == 0
        if not (x2_const or y2_const):
            r2, p2 = stats.pearsonr(x2, y2)
            rs2, ps2 = stats.spearmanr(x2, y2)
        else:
            r2, p2, rs2, ps2 = np.nan, np.nan, np.nan, np.nan
        ax2.scatter(x2, y2, alpha=0.4, s=20, c='darkorange')
        ax2.set_xlabel('AlphaGenome Histone LFC (mean)', fontsize=12)
        ax2.set_ylabel('DNABERT-2 EZH2 Peak Probability', fontsize=12)
        if not (x2_const or y2_const):
            ax2.set_title(f'{cell_name}: Histone LFC vs EZH2 Prob\n'
                          f'Pearson r={r2:.3f} (p={p2:.2e})\n'
                          f'Spearman ρ={rs2:.3f} (p={ps2:.2e})', fontsize=11)
        else:
            ax2.set_title(f'{cell_name}: Histone LFC vs EZH2 Prob\n(constant - N/A)', fontsize=11)
        ax2.grid(True, alpha=0.3)
    else:
        ax2.hist(y, bins=50, color='steelblue', alpha=0.7, edgecolor='white')
        ax2.set_xlabel('DNABERT-2 EZH2 Peak Probability', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title(f'{cell_name}: DNABERT-2 Probability Distribution\n'
                      f'{n_pos}/{len(y)} genes ({100*n_pos/len(y):.1f}%) predicted as EZH2 peak\n'
                      f'(H3K27me3 data not available)', fontsize=11)
        ax2.axvline(0.5, color='red', linestyle='--', alpha=0.5, label='threshold=0.5')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(output_dir, f"{cell_name}_correlation.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Plot saved: {fig_path}")

    # 9. 상위 유전자
    print(f"\n🏆 Top 20 genes by RNA_LFC_absmax:")
    report_cols = ['Target_Gene', 'RNA_LFC_absmax', 'DNABERT2_EZH2_prob', 'Rank_Score']
    if has_histone:
        report_cols.insert(2, 'Histone_LFC_mean')
    top = df_merged.nlargest(20, 'Rank_Score')
    top_cols = [c for c in report_cols if c in top.columns]
    print(top[top_cols].to_string(index=False))

    print("\n✅ Integration analysis complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True)
    parser.add_argument("--ranking_dir",
                        default="/home/dongwookim/alphagenome_research/test_code/results_scorer")
    parser.add_argument("--output_dir",
                        default="/home/dongwookim/final_SBC/result/integration")
    args = parser.parse_args()
    main(args.cell, args.ranking_dir, args.output_dir)