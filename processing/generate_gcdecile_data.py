"""
GC-Decile Matched Dataset 생성기 (Positive + Negative)
=======================================================
merged_peaks.bed → peak 중심 기준 SEQ_LEN bp로 리사이즈 → Positive FASTA
→ 10배 candidate negative → GC Decile 매칭 → Negative FASTA

SEQ_LEN을 바꾸면 512bp, 1024bp 등 원하는 길이로 생성 가능.

데이터셋 이름 구분:
  기존: seq_512/              (1% bin GC matching, 기존 스크립트)
  신규: seq_512_gcdecile/     (decile GC matching)
  신규: seq_1024_gcdecile/    (decile GC matching, 1024bp)
"""

import os
import subprocess
import random
from collections import defaultdict
import numpy as np

# ============================================================
# 경로 설정 — SEQ_LEN만 바꾸면 512/1024 모두 대응
# ============================================================
BASE_DIR = os.path.join("..", "data", "processed")
REF_DIR = os.path.join("..", "data", "reference")
os.makedirs(REF_DIR, exist_ok=True)

HG38_FASTA = os.path.join(REF_DIR, "hg38.fa")
HG38_FASTA_GZ = os.path.join(REF_DIR, "hg38.fa.gz")
CHROM_SIZES = os.path.join(BASE_DIR, "hg38.chrom.sizes")

# 원본 peak 파일 (chrom  start  end)
MERGED_PEAKS_BED = os.path.join(BASE_DIR, "merged_peaks.bed")

SEQ_LEN = 512          # ← 512 또는 1024로 변경
N_DECILES = 10
HALF_LEN = SEQ_LEN // 2

# 출력 디렉토리
WORK_DIR = os.path.join(BASE_DIR, f"seq_{SEQ_LEN}_gcdecile")
os.makedirs(WORK_DIR, exist_ok=True)

# Positive 파일
POS_BED = os.path.join(WORK_DIR, f"positive_{SEQ_LEN}bp.bed")
POS_FASTA = os.path.join(WORK_DIR, f"positive_{SEQ_LEN}bp.fasta")

# Candidate Negative 중간 파일
CANDIDATE_NEG_BED = os.path.join(WORK_DIR, "candidate_negative.bed")
CANDIDATE_NEG_FASTA = os.path.join(WORK_DIR, "candidate_negative.fasta")

# 최종 Negative 출력
FINAL_NEG_BED = os.path.join(WORK_DIR, "gc_decile_negative.bed")
FINAL_NEG_FASTA = os.path.join(WORK_DIR, "gc_decile_negative.fasta")

random.seed(42)
np.random.seed(42)


# ============================================================
# Helper functions
# ============================================================
def calculate_gc(seq):
    seq = seq.upper()
    gc_count = seq.count('G') + seq.count('C')
    return gc_count / len(seq) if len(seq) > 0 else 0.0


def assign_decile(gc_ratio, bin_edges):
    for i in range(len(bin_edges) - 1):
        if gc_ratio <= bin_edges[i + 1]:
            return i
    return len(bin_edges) - 2


# ============================================================
# 1. hg38 준비
# ============================================================
print("1. hg38 Reference Genome 확인 중...")
if not os.path.exists(HG38_FASTA):
    if not os.path.exists(HG38_FASTA_GZ):
        print("   -> hg38.fa.gz 다운로드 중 (약 900MB)...")
        import urllib.request
        urllib.request.urlretrieve(
            "http://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
            HG38_FASTA_GZ
        )
    print("   -> 압축 해제 중...")
    subprocess.run(f"gunzip -c {HG38_FASTA_GZ} > {HG38_FASTA}", shell=True, check=True)
print("   ✅ hg38.fa 준비 완료.")


# ============================================================
# 2. merged_peaks.bed → peak 중심 기준 SEQ_LEN bp BED 생성
# ============================================================
print(f"\n2. merged_peaks.bed → peak 중심 ± {HALF_LEN}bp = {SEQ_LEN}bp BED 생성...")

peak_count = 0
with open(MERGED_PEAKS_BED, "r") as f_in, open(POS_BED, "w") as f_out:
    for line in f_in:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        chrom = parts[0]
        start = int(parts[1])
        end = int(parts[2])

        # peak 중심 계산
        center = (start + end) // 2
        new_start = center - HALF_LEN
        new_end = center + HALF_LEN

        # 음수 좌표 방지
        if new_start < 0:
            continue

        f_out.write(f"{chrom}\t{new_start}\t{new_end}\n")
        peak_count += 1

print(f"   -> {peak_count}개 peak → {SEQ_LEN}bp 리사이즈 완료: {POS_BED}")


# ============================================================
# 3. Positive FASTA 추출 + GC Decile 분석
# ============================================================
print(f"\n3. Positive {SEQ_LEN}bp FASTA 추출 및 GC 분석...")
subprocess.run(
    f"bedtools getfasta -fi {HG38_FASTA} -bed {POS_BED} -fo {POS_FASTA}",
    shell=True, check=True
)

# GC 비율 계산 (N 포함 서열 제외)
pos_gc_ratios = []
valid_pos_count = 0
with open(POS_FASTA, "r") as f:
    for line in f:
        if not line.startswith(">"):
            seq = line.strip()
            if 'N' not in seq.upper() and len(seq) == SEQ_LEN:
                pos_gc_ratios.append(calculate_gc(seq))
                valid_pos_count += 1

pos_count = valid_pos_count
print(f"   -> {pos_count}개 유효 Positive 서열 (N 제외)")

# Decile 경계 계산
bin_edges = np.quantile(pos_gc_ratios, np.linspace(0, 1, N_DECILES + 1))
bin_edges[-1] += 1e-6

print(f"   -> GC Decile 경계값:")
for i in range(N_DECILES):
    print(f"      Decile {i}: {bin_edges[i]:.4f} ~ {bin_edges[i+1]:.4f}")

# Decile별 카운트
pos_decile_counts = defaultdict(int)
for gc in pos_gc_ratios:
    d = assign_decile(gc, bin_edges)
    pos_decile_counts[d] += 1

print(f"   -> Decile별 Positive 분포:")
for d in range(N_DECILES):
    cnt = pos_decile_counts[d]
    print(f"      Decile {d}: {cnt} ({100*cnt/pos_count:.1f}%)")


# ============================================================
# 4. 10배수 Candidate Negative 생성
# ============================================================
print(f"\n4. 10배수 Candidate Negative 생성 ({pos_count * 10}개 목표)...")
subprocess.run(
    f"bedtools shuffle -i {POS_BED} -g {CHROM_SIZES} -excl {POS_BED} -noOverlapping "
    f"-chrom -seed 42 | awk '{{for(i=0;i<10;i++)print}}' | "
    f"bedtools shuffle -i - -g {CHROM_SIZES} -excl {POS_BED} -noOverlapping > {CANDIDATE_NEG_BED}",
    shell=True, check=True
)
subprocess.run(
    f"bedtools getfasta -fi {HG38_FASTA} -bed {CANDIDATE_NEG_BED} -fo {CANDIDATE_NEG_FASTA}",
    shell=True, check=True
)


# ============================================================
# 5. Candidate를 Decile별로 분류 + Rejection Sampling
# ============================================================
print("\n5. GC-Decile 매칭 (Rejection Sampling)...")

candidate_by_decile = defaultdict(list)

with open(CANDIDATE_NEG_FASTA, "r") as f_fa, open(CANDIDATE_NEG_BED, "r") as f_bed:
    fasta_lines = f_fa.readlines()
    bed_lines = f_bed.readlines()

    for i in range(0, len(fasta_lines), 2):
        header = fasta_lines[i].strip()
        seq = fasta_lines[i + 1].strip()
        bed_info = bed_lines[i // 2].strip()

        if 'N' in seq.upper() or len(seq) != SEQ_LEN:
            continue

        gc = calculate_gc(seq)
        d = assign_decile(gc, bin_edges)
        candidate_by_decile[d].append((header, seq, bed_info))

print(f"   -> Decile별 Candidate 수:")
for d in range(N_DECILES):
    available = len(candidate_by_decile[d])
    needed = pos_decile_counts[d]
    status = "✅" if available >= needed else "⚠️ 부족"
    print(f"      Decile {d}: {available} available, {needed} needed {status}")

# 각 decile에서 필요한 만큼 샘플링
matched_negatives = []
for d in range(N_DECILES):
    needed = pos_decile_counts[d]
    available = candidate_by_decile[d]

    if len(available) >= needed:
        sampled = random.sample(available, needed)
    else:
        sampled = available
        print(f"   ⚠️  Decile {d}: {len(available)}/{needed}개만 매칭 가능")

    matched_negatives.extend(sampled)

random.shuffle(matched_negatives)


# ============================================================
# 6. 최종 결과 저장
# ============================================================
print(f"\n6. 최종 GC-Decile Matched Negative 저장...")
with open(FINAL_NEG_FASTA, "w") as f_fa, open(FINAL_NEG_BED, "w") as f_bed:
    for header, seq, bed_info in matched_negatives:
        f_fa.write(f"{header}\n{seq}\n")
        f_bed.write(f"{bed_info}\n")


# ============================================================
# 7. 매칭 품질 검증
# ============================================================
print(f"\n7. 매칭 품질 검증...")
neg_gc_ratios = [calculate_gc(seq) for _, seq, _ in matched_negatives]
neg_decile_counts = defaultdict(int)
for gc in neg_gc_ratios:
    d = assign_decile(gc, bin_edges)
    neg_decile_counts[d] += 1

print(f"\n   {'Decile':<10} {'Pos Count':<12} {'Pos %':<10} {'Neg Count':<12} {'Neg %':<10} {'Diff'}")
print(f"   {'-'*64}")
total_neg = len(matched_negatives)
for d in range(N_DECILES):
    p_cnt = pos_decile_counts[d]
    n_cnt = neg_decile_counts[d]
    p_pct = 100 * p_cnt / pos_count
    n_pct = 100 * n_cnt / total_neg if total_neg > 0 else 0
    diff = abs(p_pct - n_pct)
    print(f"   {d:<10} {p_cnt:<12} {p_pct:<10.1f} {n_cnt:<12} {n_pct:<10.1f} {diff:.1f}%")

print(f"\n🎉 GC-Decile Matched Dataset 생성 완료!")
print(f"   -> SEQ_LEN: {SEQ_LEN}bp")
print(f"   -> Positive: {pos_count}개")
print(f"   -> Negative: {total_neg}개 (목표: {pos_count})")
print(f"   -> 저장 위치: {WORK_DIR}/")
print(f"      - Positive: {POS_FASTA}")
print(f"      - Negative: {FINAL_NEG_FASTA}")