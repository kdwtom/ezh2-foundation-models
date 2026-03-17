import os
import gzip
import csv
import pandas as pd

METADATA_CSV = "/home/dongwookim/COGS181/data/EZH2_original/metadata.csv"
EZH2_ROOT = "/home/dongwookim/COGS181/data/EZH2_original"
OUT_ROOT = "/home/dongwookim/final_SBC/data"

NARROWPEAK_COLS = [
    "chrom", "start", "end", "name", "score",
    "strand", "signalValue", "pValue", "qValue", "peak",
]


def load_cell_encff_map(metadata_path):
    """metadata.csv에서 Cell_Line -> File_Accession 매핑을 반환한다.
    공백이 포함된 cell line 이름은 언더스코어로 치환한다."""
    mapping = {}
    with open(metadata_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cell = row["Cell_Line"].strip().replace(" ", "_")
            accession = row["File_Accession"].strip()
            mapping[cell] = accession
    return mapping


def main():
    cell_map = load_cell_encff_map(METADATA_CSV)
    print(f"Loaded {len(cell_map)} cell lines from metadata.csv\n")

    for cell, encff in sorted(cell_map.items()):
        bed_gz_path = os.path.join(EZH2_ROOT, f"{encff}.bed.gz")

        if not os.path.exists(bed_gz_path):
            print(f"[SKIP] {cell}: {bed_gz_path} not found")
            continue

        df = pd.read_csv(
            bed_gz_path, sep="\t", header=None,
            names=NARROWPEAK_COLS, compression="gzip",
        )

        bed_df = pd.DataFrame({
            "chrom": df["chrom"],
            "start": df["start"],
            "end": df["end"],
            "name": [f"{cell}_peak_{i}" for i in range(len(df))],
            "score": df["score"],
            "strand": "+",
        })

        out_dir = os.path.join(OUT_ROOT, cell)
        os.makedirs(out_dir, exist_ok=True)

        bed_path = os.path.join(out_dir, f"{cell}_EZH2_for_HOMER.bed")
        bed_df.to_csv(bed_path, sep="\t", header=False, index=False)
        print(f"[OK] {cell}: {bed_path} ({len(bed_df)} peaks)")

    print("\nDone!")


if __name__ == "__main__":
    main()