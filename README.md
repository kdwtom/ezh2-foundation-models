# EZH2 Foundation Models

**Systematic Evaluation of DNA Foundation Models for EZH2 Binding Site Prediction and Functional Impact Analysis**

Dongwoo Kim — UC San Diego / KAIST

## Overview

This repository contains code for evaluating DNA foundation models (DNABERT-2, MutBERT) for EZH2 binding site prediction, AlphaGenome in silico mutagenesis of EZH2-associated motifs, and experimental validation using cardiomyocyte EZH1 knockout data.

### Key Results

| Task | Metric | Value |
|------|--------|-------|
| EZH2 peak classification (best model) | AUROC | 0.837 |
| EZH2 peak classification (best model) | AUPRC | 0.864 |
| Cross-cell-type validation (EZH2 ChIP-seq) | AUROC | 0.940 |
| Cross-cell-type validation (GC-matched) | AUROC | 0.908 |
| H3K27me3 indirect validation | AUROC | 0.697 |

## Repository Structure

```
├── processing/              # DNABERT-2 / MutBERT fine-tuning scripts
├── analysis/                # GC-decile matching, saliency, embedding analysis, Cardiomyocyte benchmark scripts
├── alphagenome/             # AlphaGenome ISM pipeline
├── homer                    # HOMER anaylsis python scripts
├── scripts/                 # SLURM submission scripts
├── LICENSE                  # MIT License
└── README.md
```

## Models

- **DNABERT-2** (1024 bp, GC-decile): Best overall performance
- **MutBERT** (1024 bp, GC-decile): Competitive performance, better zero-shot embeddings
- **AlphaGenome**: In silico mutagenesis via `predict_variant` API

## Data

### Public Data (ENCODE)
- EZH2 ChIP-seq narrowPeak files from 15 ENCODE cell lines
- Download instructions: see /processing/download_ezh2.py

### Validation Data
- Cardiomyocyte EZH2 ChIP-seq and H3K27me3 data are **unpublished** and not included in this repository
- Contact the authors for access

## Requirements

```
# DNABERT-2 / MutBERT environment
conda create -n dnabert2 python=3.10
pip install torch transformers scikit-learn pyfaidx matplotlib

# AlphaGenome environment
conda create -n alphagenome python=3.11
pip install alphagenome
```

## Usage

### Fine-tuning DNABERT-2
```bash
python training/train_dnabert2.py \
    --seq_len 1024 \
    --gc_matching decile \
    --output_dir models/dnabert2_1024_gcdecile
```

### AlphaGenome ISM
```bash
python alphagenome/new_ism_motif.py \
    --cell_name K562 \
    --output_dir results/
```

### Validation
```bash
python validation/benchmark_ezh2_direct.py \
    --wt_file data/WT_stg5_EZH2.narrowPeak \
    --model_path models/dnabert2_1024_gcdecile/best_model \
    --seq_len 1024
```

## Citation

If you use this code, please cite:

```
@article{kim2026ezh2,
  title={Systematic Evaluation of DNA Foundation Models for EZH2 Binding Site Prediction and Functional Impact Analysis},
  author={Kim, Dongwoo},
  year={2026}
}
```

## License

Code: [MIT License](LICENSE)

Manuscript: CC BY 4.0
