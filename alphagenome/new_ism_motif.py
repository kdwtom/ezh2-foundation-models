import os
import sys
import argparse
import random
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

from alphagenome.data import genome
from alphagenome.models import dna_client
from alphagenome_research.model import dna_model
from pyfaidx import Fasta

os.environ['XLA_FLAGS'] = ' '.join([
    '--xla_gpu_deterministic_ops',
    '--xla_gpu_enable_scatter_determinism_expander=True',
    '--xla_gpu_enable_triton_gemm=False',
])
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.95'

CELL_ONTOLOGY_MAP = {
    "H1":      "EFO:0003042",
    "A673":    "EFO:0001099",
    "PC-3":    "EFO:0001258",
    "PC-9":    "EFO:0001259",
    "GM12878": "EFO:0002784",
    "K562":    "EFO:0002067",
    "HepG2":   "EFO:0001187",
    "GM23248": "EFO:0002784",
    "HCT116":  "EFO:0002824",
    "astrocyte":                          "CL:0000127",
    "B_cell":                             "CL:0000236",
    "DND-41":                             "EFO:0002363",
    "endothelial_cell_of_umbilical_vein": "CL:0002618",
    "fibroblast_of_dermis":               "CL:0002551",
    "fibroblast_of_lung":                 "CL:0002553",
    "HeLa-S3":                            "EFO:0002791",
    "hepatocyte":                         "CL:0000182",
    "keratinocyte":                       "CL:0000312",
    "mammary_epithelial_cell":            "CL:0002327",
    "myotube":                            "CL:0002372",
    "neural_cell":                        "CL:0002319",
    "neural_progenitor_cell":             "CL:0011020",
    "OCI-LY1":                            "EFO:0006714",
    "SK-N-MC":                            "EFO:0002330",
    "skeletal_muscle_myoblast":           "CL:0000056",
    "GM23338":                            "EFO:0002784",
}

VALID_CHROMS = set([f'chr{i}' for i in range(1, 23)] + ['chrX', 'chrY', 'chrM'])
GTF_PATH = '../../final_SBC/data/common_data/gencode.v46.annotation.gtf.gz.feather'
HG38_FASTA = '/home/dongwookim/final_SBC/data/common_data/hg38.fa'
MAX_DISTANCE = 500_000

EPS = 0.001  # GeneMaskLFCScorer와 동일한 epsilon


def generate_random_sequence(length, seed):
    random.seed(seed)
    return "".join(random.choices(['A', 'C', 'G', 'T'], k=length))


def load_motif_bed(file_path):
    print(f"📂 Reading Motif BED: {file_path}")
    df = pd.read_csv(file_path, sep='\t', header=None,
                     names=['chrom','start','end','peak_id','score','strand'],
                     on_bad_lines='skip')
    df['start'] = pd.to_numeric(df['start'], errors='coerce')
    df['end']   = pd.to_numeric(df['end'],   errors='coerce')
    df = df.dropna(subset=['start','end'])
    df['start'] = df['start'].astype(int)
    df['end']   = df['end'].astype(int)
    print(f"✅ {len(df)} motifs loaded.")
    return df


def load_gtf():
    """GTF에서 protein-coding 유전자 + exon 정보 로드"""
    print("🧬 Loading GTF...")
    if os.path.exists(GTF_PATH):
        df = pd.read_feather(GTF_PATH)
    else:
        url = 'https://storage.googleapis.com/alphagenome/reference/gencode/hg38/gencode.v46.annotation.gtf.gz.feather'
        df = pd.read_feather(url)

    # 유전자 정보
    genes = df[df['Feature'].str.lower() == 'gene'].copy()
    genes = genes[genes['gene_type'].str.lower() == 'protein_coding']
    print(f"   protein-coding genes: {len(genes):,}")

    gene_df = pd.DataFrame({
        'chrom':     genes['Chromosome'].values,
        'start':     genes['Start'].astype(int).values,
        'end':       genes['End'].astype(int).values,
        'strand':    genes['Strand'].values,
        'gene_name': genes['gene_name'].values,
    }).reset_index(drop=True)
    gene_df['tss'] = np.where(gene_df['strand'] == '+', gene_df['start'], gene_df['end'])

    # exon 정보 (RNA log fold change 계산용)
    exons = df[df['Feature'].str.lower() == 'exon'].copy()
    exons = exons[exons['gene_type'].str.lower() == 'protein_coding']
    exon_df = pd.DataFrame({
        'chrom':     exons['Chromosome'].values,
        'start':     exons['Start'].astype(int).values,
        'end':       exons['End'].astype(int).values,
        'gene_name': exons['gene_name'].values,
    }).reset_index(drop=True)
    print(f"   exons: {len(exon_df):,}")

    return gene_df, exon_df


def get_nearby_genes(gene_df, chrom, center, window_start, window_end):
    return gene_df[
        (gene_df['chrom'] == chrom) &
        (gene_df['tss'] >= window_start) &
        (gene_df['tss'] <= window_end) &
        (np.abs(gene_df['tss'] - center) <= MAX_DISTANCE)
    ].copy()


def build_exon_mask(exon_df, gene_name, interval_start, interval_end):
    """
    주어진 유전자의 exon 영역을 1MB 윈도우 내 boolean mask로 반환.
    """
    exons = exon_df[exon_df['gene_name'] == gene_name]
    seq_len = interval_end - interval_start
    mask = np.zeros(seq_len, dtype=bool)

    for _, ex in exons.iterrows():
        s = max(0, int(ex['start']) - interval_start)
        e = min(seq_len, int(ex['end']) - interval_start)
        if s < e:
            mask[s:e] = True
    return mask


def compute_rna_lfc_for_gene(ref_track, alt_track, exon_mask):
    """
    GeneMaskLFCScorer 공식 수동 재현:
      log(mean(ALT_exon) + eps) - log(mean(REF_exon) + eps)
    """
    if exon_mask.sum() == 0:
        return np.nan

    ref_mean = float(np.mean(ref_track[exon_mask]))
    alt_mean = float(np.mean(alt_track[exon_mask]))

    return float(np.log(alt_mean + EPS) - np.log(ref_mean + EPS))


def compute_histone_lfc(ref_track, alt_track, center_idx, width=2001):
    """
    CenterMaskScorer DIFF_SUM_LOG2 수동 재현:
      log2((sum(ALT_window) + 1) / (sum(REF_window) + 1))
    """
    half = width // 2
    s = max(0, center_idx - half)
    e = min(len(ref_track), center_idx + half + 1)

    ref_sum = float(np.sum(ref_track[s:e]))
    alt_sum = float(np.sum(alt_track[s:e]))

    return float(np.log2((alt_sum + 1) / (ref_sum + 1)))


# ==========================================
# Main
# ==========================================
def main(cell_name, motif_rank, input_dir, output_dir):
    random.seed(42)
    np.random.seed(42)

    print(f"🚀 {cell_name} | Motif rank: {motif_rank}")

    ontology_id = CELL_ONTOLOGY_MAP.get(cell_name)
    if not ontology_id:
        print(f"❌ Ontology ID not found for {cell_name}")
        sys.exit(1)

    # Kaggle 인증
    if os.path.exists('kaggle.json'):
        with open('kaggle.json') as f:
            data = json.load(f)
        os.environ['KAGGLE_USERNAME'] = data['username']
        os.environ['KAGGLE_KEY']      = data['key']

    print("📦 Loading AlphaGenome Model...")
    model = dna_model.create_from_kaggle('all_folds')

    print("🧬 Loading hg38 reference genome...")
    ref_genome = Fasta(HG38_FASTA, as_raw=True)

    gene_df, exon_df = load_gtf()

    # BED 로드
    bed_path = os.path.join(
        input_dir, cell_name,
        f"{cell_name}_homerMotif{motif_rank}_Target_Coordinates.bed"
    )
    if not os.path.exists(bed_path):
        print(f"❌ BED not found: {bed_path}")
        sys.exit(1)

    df_motifs = load_motif_bed(bed_path)
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    skipped = 0

    for idx, row in tqdm(df_motifs.iterrows(), total=len(df_motifs)):
        chrom   = str(row['chrom'])
        m_start = int(row['start'])
        m_end   = int(row['end'])
        peak_id = str(row['peak_id'])

        if chrom not in VALID_CHROMS:
            skipped += 1
            continue

        motif_len   = m_end - m_start
        shuffle_seq = generate_random_sequence(motif_len, seed=42 + idx)

        # hg38에서 실제 reference 서열
        try:
            ref_bases = ref_genome[chrom][m_start:m_end].upper()
        except Exception as e:
            print(f"⚠️  Ref read error at {peak_id}: {e}")
            skipped += 1
            continue

        if len(ref_bases) != motif_len or 'N' in ref_bases:
            skipped += 1
            continue

        # Variant 생성 (position = 1-based)
        try:
            variant = genome.Variant(
                chromosome=chrom,
                position=m_start + 1,
                reference_bases=ref_bases,
                alternate_bases=shuffle_seq,
            )
            variant.name = peak_id
        except ValueError as e:
            print(f"⚠️  Variant error at {peak_id}: {e}")
            skipped += 1
            continue

        # 1MB 윈도우
        center_interval = genome.Interval(chrom, m_start, m_end)
        input_interval  = center_interval.resize(2**20)
        center          = (m_start + m_end) // 2

        # 윈도우 내 유전자
        nearby_genes = get_nearby_genes(
            gene_df, chrom, center,
            input_interval.start, input_interval.end
        )
        if nearby_genes.empty:
            skipped += 1
            continue

        # ==========================================
        # predict_variant: 한 번 호출 (작동 확인된 코드 패턴)
        #
        # ontology_terms=[ontology_id]로 RNA + CHIP_HISTONE 함께 요청
        # Histone: filter_to_unstranded() 후 histone_mark 필터 (대소문자 무시)
        # ==========================================
        try:
            vout = model.predict_variant(
                interval=input_interval,
                variant=variant,
                requested_outputs={
                    dna_client.OutputType.RNA_SEQ,
                    dna_client.OutputType.CHIP_HISTONE,
                },
                ontology_terms=[ontology_id],
            )
        except Exception as e:
            print(f"❌ predict_variant failed for {peak_id}: {e}")
            skipped += 1
            continue

        # 첫 모티프 디버그
        if idx == df_motifs.index[0]:
            ref_rna = vout.reference.rna_seq
            print(f"   [Debug] REF RNA-seq values shape: {ref_rna.values.shape}")
            print(f"   [Debug] REF RNA-seq metadata: {len(ref_rna.metadata)} tracks")
            if vout.reference.chip_histone is not None:
                hist_all = vout.reference.chip_histone
                print(f"   [Debug] REF CHIP_HISTONE shape: {hist_all.values.shape}")
                print(f"   [Debug] CHIP_HISTONE metadata columns: {list(hist_all.metadata.columns)}")
                if 'histone_mark' in hist_all.metadata.columns:
                    print(f"   [Debug] Histone marks: {hist_all.metadata['histone_mark'].unique()}")
                # unstranded 필터 후
                hist_unstr = hist_all.filter_to_unstranded()
                print(f"   [Debug] After filter_to_unstranded: {hist_unstr.values.shape}")
                if 'histone_mark' in hist_unstr.metadata.columns:
                    h3k_mask_dbg = hist_unstr.metadata['histone_mark'].str.upper().str.contains('H3K27ME3')
                    print(f"   [Debug] H3K27me3 unstranded tracks: {h3k_mask_dbg.sum()}")
            else:
                print(f"   [Debug] REF CHIP_HISTONE: None")

        # --- RNA-seq: 유전자별 exon mask log fold change ---
        rna_vals_ref = vout.reference.rna_seq.values
        rna_vals_alt = vout.alternate.rna_seq.values
        if rna_vals_ref.shape[1] == 0:
            # ontology에 해당하는 RNA 트랙이 없음 → skip
            skipped += 1
            continue
        ref_rna_mean = rna_vals_ref.mean(axis=1)  # (seq_len,)
        alt_rna_mean = rna_vals_alt.mean(axis=1)

        # --- CHIP_HISTONE: variant 중심 log2 ratio ---
        # filter_to_unstranded() + histone_mark 필터
        # unstranded가 없으면 stranded 전체 사용
        histone_score = np.nan
        if vout.reference.chip_histone is not None and vout.alternate.chip_histone is not None:
            ref_hist_unstr = vout.reference.chip_histone.filter_to_unstranded()
            alt_hist_unstr = vout.alternate.chip_histone.filter_to_unstranded()

            # unstranded 트랙이 0개면 → stranded 포함 전체 사용
            if ref_hist_unstr.values.shape[1] == 0:
                ref_hist_unstr = vout.reference.chip_histone
                alt_hist_unstr = vout.alternate.chip_histone

            hist_meta = ref_hist_unstr.metadata

            if hist_meta.shape[0] == 0:
                pass  # 트랙 자체가 없으면 histone_score = NaN 유지
            elif 'histone_mark' in hist_meta.columns:
                h3k_mask = hist_meta['histone_mark'].str.upper().str.contains('H3K27ME3').values
                if h3k_mask.sum() > 0:
                    ref_h = ref_hist_unstr.values[:, h3k_mask].mean(axis=1)
                    alt_h = alt_hist_unstr.values[:, h3k_mask].mean(axis=1)
                else:
                    # H3K27me3가 없으면 전체 histone 평균
                    ref_h = ref_hist_unstr.values.mean(axis=1)
                    alt_h = alt_hist_unstr.values.mean(axis=1)

                center_idx = center - input_interval.start
                histone_score = compute_histone_lfc(ref_h, alt_h, center_idx)
            else:
                ref_h = ref_hist_unstr.values.mean(axis=1)
                alt_h = alt_hist_unstr.values.mean(axis=1)
                center_idx = center - input_interval.start
                histone_score = compute_histone_lfc(ref_h, alt_h, center_idx)

        # 유전자별 RNA score 계산
        for _, gene in nearby_genes.iterrows():
            gname = gene['gene_name']
            exon_mask = build_exon_mask(
                exon_df, gname,
                input_interval.start, input_interval.end
            )
            rna_lfc = compute_rna_lfc_for_gene(ref_rna_mean, alt_rna_mean, exon_mask)

            all_results.append({
                'Peak_ID':       peak_id,
                'Chrom':         chrom,
                'Motif_Start':   m_start,
                'Motif_End':     m_end,
                'Target_Gene':   gname,
                'TSS':           int(gene['tss']),
                'Dist':          abs(int(gene['tss']) - center),
                'RNA_LFC':       rna_lfc,
                'Histone_LFC':   histone_score,
            })

    print(f"\n✅ Done. Processed: {len(df_motifs)-skipped}, Skipped: {skipped}")

    if not all_results:
        print("⚠️  결과 없음.")
        return

    # CSV 저장
    df_out = pd.DataFrame(all_results)
    out_path = os.path.join(
        output_dir,
        f"{cell_name}_homerMotif{motif_rank}_scores.csv"
    )
    df_out.to_csv(out_path, index=False)
    print(f"💾 Raw scores saved: {out_path}")

    # 유전자별 요약 랭킹
    # Rank_Score = RNA_LFC_absmax만 사용 (H3K27me3 데이터 유무에 관계없이 일관된 기준)
    summary = df_out.groupby('Target_Gene').agg(
        RNA_LFC_mean=('RNA_LFC', 'mean'),
        RNA_LFC_absmax=('RNA_LFC', lambda x: x.abs().max()),
        Histone_LFC_mean=('Histone_LFC', 'mean'),
        Histone_LFC_absmax=('Histone_LFC', lambda x: x.abs().max() if x.notna().any() else np.nan),
        n_peaks=('Peak_ID', 'nunique'),
    ).reset_index()

    # Rank_Score: RNA만 사용
    summary['Rank_Score'] = summary['RNA_LFC_absmax'].fillna(0)
    summary = summary.sort_values('Rank_Score', ascending=False)

    # H3K27me3 가용 여부 플래그
    has_histone = summary['Histone_LFC_mean'].notna().any() and (summary['Histone_LFC_mean'].abs() > 1e-6).any()
    summary['Histone_Available'] = has_histone

    summary_path = os.path.join(
        output_dir,
        f"{cell_name}_homerMotif{motif_rank}_gene_ranking.csv"
    )
    summary.to_csv(summary_path, index=False)
    print(f"📊 Gene ranking saved: {summary_path}")
    print(f"   Ranking by: RNA_LFC_absmax only")
    print(f"   H3K27me3 data available: {has_histone}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell",         required=True)
    parser.add_argument("--input_root",   default="/home/dongwookim/final_SBC/data")
    parser.add_argument("--output_root",  default="./results_scorer")
    args = parser.parse_args()
    main(args.cell, 1, args.input_root, args.output_root)