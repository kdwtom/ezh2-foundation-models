"""
HOMER knownResults.txt 파싱 → Supplementary Table 생성
각 cell line의 top 3 known motifs를 추출하여 LaTeX 테이블로 출력
"""

import os
import pandas as pd

HOMER_BASE = "/home/dongwookim/homer/result"

CELLS = [
    "A673", "astrocyte", "B_cell", "DND-41",
    "endothelial_cell_of_umbilical_vein", "fibroblast_of_dermis",
    "fibroblast_of_lung", "GM12878", "GM23248", "GM23338",
    "H1", "HCT116", "HeLa-S3", "hepatocyte", "HepG2",
    "K562", "keratinocyte", "mammary_epithelial_cell", "myotube",
    "neural_cell", "neural_progenitor_cell", "OCI-LY1",
    "PC-3", "PC-9", "SK-N-MC", "skeletal_muscle_myoblast",
]

OUTPUT_DIR = "/home/dongwookim/COGS181/data/processed/paper_figures"


def parse_known_results(filepath):
    """knownResults.txt 파싱 → DataFrame"""
    rows = []
    with open(filepath, 'r') as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue
            # 컬럼: Motif Name, Consensus, P-value, Log P-value,
            #        q-value, # Target, % Target, # Background, % Background
            motif_full = parts[0]
            consensus = parts[1]
            p_value = parts[2]
            log_p = parts[3]
            q_value = parts[4] if len(parts) > 4 else "N/A"
            n_target = parts[5] if len(parts) > 5 else "N/A"
            pct_target = parts[6] if len(parts) > 6 else "N/A"
            n_bg = parts[7] if len(parts) > 7 else "N/A"
            pct_bg = parts[8] if len(parts) > 8 else "N/A"

            # Motif name에서 TF family 추출 (첫 번째 '/' 앞)
            motif_name = motif_full.split('/')[0].split('(')[0].strip()
            motif_family = motif_full.split('(')[1].split(')')[0] if '(' in motif_full else ''

            rows.append({
                'motif_full': motif_full,
                'motif_name': motif_name,
                'motif_family': motif_family,
                'consensus': consensus,
                'p_value': p_value,
                'log_p': log_p,
                'pct_target': pct_target,
                'pct_bg': pct_bg,
            })
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = []

    for cell in CELLS:
        known_path = os.path.join(HOMER_BASE, cell, "HOMER_Results", "knownResults.txt")
        if not os.path.exists(known_path):
            print(f"⚠️  {cell}: knownResults.txt not found")
            continue

        df = parse_known_results(known_path)
        if df.empty:
            print(f"⚠️  {cell}: no motifs found")
            continue

        # Top 3 motifs
        for rank, (_, row) in enumerate(df.head(3).iterrows(), 1):
            all_results.append({
                'Cell Line': cell,
                'Rank': rank,
                'Motif': row['motif_name'],
                'Family': row['motif_family'],
                'Consensus': row['consensus'],
                'P-value': row['p_value'],
                'Log P-value': row['log_p'],
                '% Target': row['pct_target'],
                '% Background': row['pct_bg'],
            })

        print(f"✅ {cell}: top motif = {df.iloc[0]['motif_name']} ({df.iloc[0]['motif_family']}), "
              f"p={df.iloc[0]['p_value']}, target={df.iloc[0]['pct_target']}")

    df_all = pd.DataFrame(all_results)

    # CSV 저장
    csv_path = os.path.join(OUTPUT_DIR, "homer_known_motifs_summary.csv")
    df_all.to_csv(csv_path, index=False)
    print(f"\n💾 CSV saved: {csv_path}")

    # Top 1 motif만 추출하여 간결한 테이블
    df_top1 = df_all[df_all['Rank'] == 1].copy()

    # LaTeX 테이블 생성
    latex_lines = []
    latex_lines.append(r"\begin{table}[h]")
    latex_lines.append(r"\centering")
    latex_lines.append(r"\caption{Top enriched known motifs at EZH2 peaks per cell line (HOMER). "
                       r"Only the highest-ranked motif per cell line is shown. "
                       r"Full results (top 3 per cell) are available in the supplementary CSV.}")
    latex_lines.append(r"\label{tab:supp_homer}")
    latex_lines.append(r"\small")
    latex_lines.append(r"\begin{tabular}{llllr}")
    latex_lines.append(r"\toprule")
    latex_lines.append(r"\textbf{Cell Line} & \textbf{Top Motif} & \textbf{Family} & "
                       r"\textbf{Log P} & \textbf{\% Target} \\")
    latex_lines.append(r"\midrule")

    for _, row in df_top1.iterrows():
        cell = row['Cell Line'].replace('_', r'\_')
        motif = row['Motif'].replace('_', r'\_')
        family = row['Family'].replace('_', r'\_')
        logp = row['Log P-value']
        pct = row['% Target']

        # Log P-value 축약
        try:
            logp_val = float(logp)
            if logp_val < -100:
                logp_str = f"{logp_val:.0f}"
            else:
                logp_str = f"{logp_val:.1f}"
        except ValueError:
            logp_str = str(logp)

        latex_lines.append(f"{cell} & {motif} & {family} & {logp_str} & {pct} \\\\")

    latex_lines.append(r"\bottomrule")
    latex_lines.append(r"\end{tabular}")
    latex_lines.append(r"\end{table}")

    latex_text = '\n'.join(latex_lines)

    # LaTeX 파일 저장
    tex_path = os.path.join(OUTPUT_DIR, "supp_table_homer.tex")
    with open(tex_path, 'w') as f:
        f.write(latex_text)
    print(f"📄 LaTeX table saved: {tex_path}")

    # 터미널에도 출력
    print(f"\n{'='*80}")
    print("LaTeX Table (copy to main.tex supplementary section):")
    print(f"{'='*80}")
    print(latex_text)

    print(f"\n✅ Done! {len(df_top1)} cell lines processed.")


if __name__ == "__main__":
    main()