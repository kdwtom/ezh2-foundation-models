"""
v1 vs v2 Integration 결과 비교 테이블 생성
===========================================
v1: dnabert2_baseline (512bp, 1% bin)
v2: dnabert2_1024_gcdecile (1024bp, decile)

출력:
  1. CSV 요약 테이블
  2. LaTeX Supplementary Table
  3. 비교 bar chart (% EZH2+ per cell)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

V1_DIR = "/home/dongwookim/final_SBC/result/integration"
V2_DIR = "/home/dongwookim/final_SBC/result/integration_v2"
OUTPUT_DIR = "/home/dongwookim/COGS181/data/processed/paper_figures"

CELLS = [
    "H1", "A673", "PC-3", "PC-9", "GM12878", "K562", "HepG2",
    "GM23248", "HCT116", "astrocyte", "B_cell", "DND-41",
    "endothelial_cell_of_umbilical_vein", "fibroblast_of_dermis",
    "fibroblast_of_lung", "HeLa-S3", "hepatocyte", "keratinocyte",
    "mammary_epithelial_cell", "myotube", "neural_cell",
    "neural_progenitor_cell", "OCI-LY1", "SK-N-MC",
    "skeletal_muscle_myoblast", "GM23338",
]


def analyze_one(csv_path):
    """하나의 integrated CSV에서 통계 추출"""
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)
    if 'DNABERT2_EZH2_prob' not in df.columns or 'RNA_LFC_absmax' not in df.columns:
        return None

    probs = df['DNABERT2_EZH2_prob'].values
    lfc = df['RNA_LFC_absmax'].values

    # NaN 제거
    mask = ~(np.isnan(probs) | np.isnan(lfc))
    probs = probs[mask]
    lfc = lfc[mask]

    if len(probs) < 5:
        return None

    n_total = len(probs)
    n_pos = (probs > 0.5).sum()
    pct_pos = 100 * n_pos / n_total

    r_pearson, p_pearson = stats.pearsonr(lfc, probs)
    r_spearman, p_spearman = stats.spearmanr(lfc, probs)

    return {
        'n_genes': n_total,
        'n_pos': n_pos,
        'pct_pos': pct_pos,
        'mean_prob': probs.mean(),
        'median_prob': np.median(probs),
        'pearson_r': r_pearson,
        'pearson_p': p_pearson,
        'spearman_r': r_spearman,
        'spearman_p': p_spearman,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    rows = []
    for cell in CELLS:
        v1_path = os.path.join(V1_DIR, f"{cell}_integrated.csv")
        v2_path = os.path.join(V2_DIR, f"{cell}_integrated.csv")

        v1 = analyze_one(v1_path)
        v2 = analyze_one(v2_path)

        row = {'Cell Line': cell}

        if v1:
            row['v1_n_genes'] = v1['n_genes']
            row['v1_pct_pos'] = v1['pct_pos']
            row['v1_mean_prob'] = v1['mean_prob']
            row['v1_pearson_r'] = v1['pearson_r']
            row['v1_pearson_p'] = v1['pearson_p']
            row['v1_spearman_r'] = v1['spearman_r']
        else:
            row['v1_n_genes'] = np.nan
            row['v1_pct_pos'] = np.nan
            row['v1_mean_prob'] = np.nan
            row['v1_pearson_r'] = np.nan
            row['v1_pearson_p'] = np.nan
            row['v1_spearman_r'] = np.nan

        if v2:
            row['v2_n_genes'] = v2['n_genes']
            row['v2_pct_pos'] = v2['pct_pos']
            row['v2_mean_prob'] = v2['mean_prob']
            row['v2_pearson_r'] = v2['pearson_r']
            row['v2_pearson_p'] = v2['pearson_p']
            row['v2_spearman_r'] = v2['spearman_r']
        else:
            row['v2_n_genes'] = np.nan
            row['v2_pct_pos'] = np.nan
            row['v2_mean_prob'] = np.nan
            row['v2_pearson_r'] = np.nan
            row['v2_pearson_p'] = np.nan
            row['v2_spearman_r'] = np.nan

        rows.append(row)

        v1_str = f"v1: {v1['pct_pos']:.1f}% pos, r={v1['pearson_r']:.3f}" if v1 else "v1: N/A"
        v2_str = f"v2: {v2['pct_pos']:.1f}% pos, r={v2['pearson_r']:.3f}" if v2 else "v2: N/A"
        print(f"  {cell:>40s}  |  {v1_str}  |  {v2_str}")

    df_summary = pd.DataFrame(rows)

    # ========== CSV 저장 ==========
    csv_path = os.path.join(OUTPUT_DIR, "integration_v1_vs_v2_summary.csv")
    df_summary.to_csv(csv_path, index=False)
    print(f"\n💾 CSV saved: {csv_path}")

    # ========== 전체 요약 통계 ==========
    print(f"\n{'='*60}")
    print("📊 Overall Summary")
    print(f"{'='*60}")
    for ver, prefix in [("v1 (512bp, 1%bin)", "v1"), ("v2 (1024bp, Decile)", "v2")]:
        col = f"{prefix}_pct_pos"
        valid = df_summary[col].dropna()
        if len(valid) > 0:
            print(f"  {ver}:")
            print(f"    Cells with data: {len(valid)}")
            print(f"    % EZH2+ mean: {valid.mean():.1f}% ± {valid.std():.1f}%")
            print(f"    % EZH2+ range: {valid.min():.1f}% - {valid.max():.1f}%")
            r_col = f"{prefix}_pearson_r"
            r_valid = df_summary[r_col].dropna()
            print(f"    Pearson r mean: {r_valid.mean():.4f} ± {r_valid.std():.4f}")

    # ========== LaTeX 테이블 ==========
    latex_lines = []
    latex_lines.append(r"\begin{table}[h]")
    latex_lines.append(r"\centering")
    latex_lines.append(r"\caption{Comparison of AlphaGenome--DNABERT-2 integration results between "
                       r"baseline (512\,bp, 1\% bin) and best model (1024\,bp, GC-decile). "
                       r"\% EZH2+ indicates the proportion of target genes predicted as EZH2 binding sites. "
                       r"Pearson $r$ measures correlation between AlphaGenome RNA LFC and DNABERT-2 probability.}")
    latex_lines.append(r"\label{tab:supp_integration}")
    latex_lines.append(r"\small")
    latex_lines.append(r"\begin{tabular}{l rr rr}")
    latex_lines.append(r"\toprule")
    latex_lines.append(r" & \multicolumn{2}{c}{\textbf{v1 (512bp, 1\%bin)}} "
                       r"& \multicolumn{2}{c}{\textbf{v2 (1024bp, Decile)}} \\")
    latex_lines.append(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}")
    latex_lines.append(r"\textbf{Cell Line} & \textbf{\% EZH2+} & \textbf{Pearson $r$} "
                       r"& \textbf{\% EZH2+} & \textbf{Pearson $r$} \\")
    latex_lines.append(r"\midrule")

    for _, row in df_summary.iterrows():
        cell = row['Cell Line'].replace('_', r'\_')

        v1_pct = f"{row['v1_pct_pos']:.1f}\\%" if not np.isnan(row['v1_pct_pos']) else "--"
        v1_r = f"{row['v1_pearson_r']:.3f}" if not np.isnan(row['v1_pearson_r']) else "--"
        v2_pct = f"{row['v2_pct_pos']:.1f}\\%" if not np.isnan(row['v2_pct_pos']) else "--"
        v2_r = f"{row['v2_pearson_r']:.3f}" if not np.isnan(row['v2_pearson_r']) else "--"

        latex_lines.append(f"{cell} & {v1_pct} & {v1_r} & {v2_pct} & {v2_r} \\\\")

    # 평균행 추가
    latex_lines.append(r"\midrule")
    v1_mean_pct = df_summary['v1_pct_pos'].dropna().mean()
    v1_mean_r = df_summary['v1_pearson_r'].dropna().mean()
    v2_mean_pct = df_summary['v2_pct_pos'].dropna().mean()
    v2_mean_r = df_summary['v2_pearson_r'].dropna().mean()
    latex_lines.append(f"\\textbf{{Mean}} & \\textbf{{{v1_mean_pct:.1f}\\%}} & "
                       f"\\textbf{{{v1_mean_r:.3f}}} & "
                       f"\\textbf{{{v2_mean_pct:.1f}\\%}} & "
                       f"\\textbf{{{v2_mean_r:.3f}}} \\\\")

    latex_lines.append(r"\bottomrule")
    latex_lines.append(r"\end{tabular}")
    latex_lines.append(r"\end{table}")

    latex_text = '\n'.join(latex_lines)
    tex_path = os.path.join(OUTPUT_DIR, "supp_table_integration_v1v2.tex")
    with open(tex_path, 'w') as f:
        f.write(latex_text)
    print(f"\n📄 LaTeX table saved: {tex_path}")

    # ========== 비교 Figure ==========
    df_plot = df_summary.dropna(subset=['v1_pct_pos', 'v2_pct_pos'])
    if len(df_plot) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # (a) % EZH2+ 비교 bar chart
        ax = axes[0]
        x_pos = np.arange(len(df_plot))
        width = 0.35
        bars1 = ax.bar(x_pos - width/2, df_plot['v1_pct_pos'], width,
                       color='#4472C4', alpha=0.8, label='v1 (512bp, 1%bin)')
        bars2 = ax.bar(x_pos + width/2, df_plot['v2_pct_pos'], width,
                       color='#ED7D31', alpha=0.8, label='v2 (1024bp, Decile)')

        ax.set_xticks(x_pos)
        ax.set_xticklabels(df_plot['Cell Line'], rotation=90, fontsize=7)
        ax.set_ylabel('% Genes Predicted as EZH2+', fontsize=11)
        ax.set_title('(a) EZH2+ Prediction Rate: v1 vs v2', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 100)

        # (b) Pearson r 비교 bar chart
        ax2 = axes[1]
        df_plot2 = df_summary.dropna(subset=['v1_pearson_r', 'v2_pearson_r'])
        if len(df_plot2) > 0:
            x_pos2 = np.arange(len(df_plot2))
            bars3 = ax2.bar(x_pos2 - width/2, df_plot2['v1_pearson_r'], width,
                           color='#4472C4', alpha=0.8, label='v1')
            bars4 = ax2.bar(x_pos2 + width/2, df_plot2['v2_pearson_r'], width,
                           color='#ED7D31', alpha=0.8, label='v2')

            ax2.set_xticks(x_pos2)
            ax2.set_xticklabels(df_plot2['Cell Line'], rotation=90, fontsize=7)
            ax2.set_ylabel('Pearson r (RNA LFC vs EZH2 Prob)', fontsize=11)
            ax2.set_title('(b) Correlation: v1 vs v2', fontsize=12, fontweight='bold')
            ax2.axhline(0, color='black', linewidth=0.5)
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        fig_path = os.path.join(OUTPUT_DIR, "integration_v1_vs_v2_comparison.png")
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📊 Comparison plot saved: {fig_path}")

    print("\n✅ Done!")


if __name__ == "__main__":
    main()