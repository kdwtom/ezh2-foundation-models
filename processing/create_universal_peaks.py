import os
import urllib.request
import subprocess
import gzip
import random
from collections import defaultdict

# --- 경로 설정 ---
BASE_DIR = os.path.join("..", "data", "processed")
REF_DIR = os.path.join("..", "data", "reference")
os.makedirs(REF_DIR, exist_ok=True)

HG38_FASTA_GZ = os.path.join(REF_DIR, "hg38.fa.gz")
HG38_FASTA = os.path.join(REF_DIR, "hg38.fa")
# 수정된 부분: BASE_OUTPUT_DIR -> BASE_DIR
CHROM_SIZES = os.path.join(BASE_DIR, "hg38.chrom.sizes")

# 실험할 시퀀스 길이 (예: 512)
SEQ_LEN = 1024
WORK_DIR = os.path.join(BASE_DIR, f"seq_{SEQ_LEN}")

POS_BED = os.path.join(WORK_DIR, "universal_positive.bed")
POS_FASTA = os.path.join(WORK_DIR, "positive.fasta")

CANDIDATE_NEG_BED = os.path.join(WORK_DIR, "candidate_negative.bed")
CANDIDATE_NEG_FASTA = os.path.join(WORK_DIR, "candidate_negative.fasta")

FINAL_NEG_BED = os.path.join(WORK_DIR, "gc_matched_negative.bed")
FINAL_NEG_FASTA = os.path.join(WORK_DIR, "gc_matched_negative.fasta")

# --- 1. hg38 레퍼런스 게놈 준비 ---
print("1. hg38 Reference Genome 준비 중...")
if not os.path.exists(HG38_FASTA):
    if not os.path.exists(HG38_FASTA_GZ):
        print("   -> hg38.fa.gz 다운로드 중 (약 900MB, 시간이 걸릴 수 있습니다)...")
        urllib.request.urlretrieve("http://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz", HG38_FASTA_GZ)
    print("   -> 압축 해제 중...")
    subprocess.run(f"gunzip -c {HG38_FASTA_GZ} > {HG38_FASTA}", shell=True, check=True)
print("   ✅ hg38.fa 준비 완료.")

# --- 2. Positive 서열 추출 및 GC 비율 계산 ---
print("\n2. Positive 서열(FASTA) 추출 및 GC 분포 분석 중...")
subprocess.run(f"bedtools getfasta -fi {HG38_FASTA} -bed {POS_BED} -fo {POS_FASTA}", shell=True, check=True)

def calculate_gc(seq):
    seq = seq.upper()
    gc_count = seq.count('G') + seq.count('C')
    # 0~100 사이의 정수(%)로 변환 (1% 단위 Binning)
    return int((gc_count / len(seq)) * 100) if len(seq) > 0 else 0

pos_gc_bins = defaultdict(int)
pos_count = 0

with open(POS_FASTA, "r") as f:
    for line in f:
        if not line.startswith(">"):
            gc_percent = calculate_gc(line.strip())
            pos_gc_bins[gc_percent] += 1
            pos_count += 1

print(f"   -> 총 {pos_count}개의 Positive 서열 분석 완료.")

# --- 3. 10배수 Candidate Negative 생성 및 추출 ---
print(f"\n3. 10배수 무작위 Candidate Negative 생성 중 ({pos_count * 10}개)...")
subprocess.run(
    f"bedtools shuffle -i {POS_BED} -g {CHROM_SIZES} -excl {POS_BED} -noOverlapping "
    f"-chrom -seed 42 | awk '{{for(i=0;i<10;i++)print}}' | " # 10배 뻥튀기 편법
    f"bedtools shuffle -i - -g {CHROM_SIZES} -excl {POS_BED} -noOverlapping > {CANDIDATE_NEG_BED}", 
    shell=True, check=True
)
subprocess.run(f"bedtools getfasta -fi {HG38_FASTA} -bed {CANDIDATE_NEG_BED} -fo {CANDIDATE_NEG_FASTA}", shell=True, check=True)

# --- 4. Candidate 분석 및 GC 매칭(Rejection Sampling) ---
print("\n4. GC-Content 매칭을 통한 최종 Negative Set 선별 중...")
candidate_by_gc = defaultdict(list)

# Candidate FASTA와 BED를 동시에 읽기 위해 파싱
with open(CANDIDATE_NEG_FASTA, "r") as f_fa, open(CANDIDATE_NEG_BED, "r") as f_bed:
    fasta_lines = f_fa.readlines()
    bed_lines = f_bed.readlines()
    
    for i in range(0, len(fasta_lines), 2):
        header = fasta_lines[i].strip()
        seq = fasta_lines[i+1].strip()
        bed_info = bed_lines[i//2].strip()
        
        gc_percent = calculate_gc(seq)
        # N(알 수 없는 염기)이 포함된 서열은 제외
        if 'N' not in seq.upper():
            candidate_by_gc[gc_percent].append((header, seq, bed_info))

# 매칭 수행
matched_negatives = []
for gc_percent, required_count in pos_gc_bins.items():
    candidates_available = candidate_by_gc[gc_percent]
    
    if len(candidates_available) >= required_count:
        # 후보가 충분하면 무작위로 필요한 만큼만 뽑음
        sampled = random.sample(candidates_available, required_count)
        matched_negatives.extend(sampled)
    else:
        # 극단적인 GC 비율이라 후보가 부족하면 있는 것만 모두 사용
        matched_negatives.extend(candidates_available)

# 순서 섞기
random.shuffle(matched_negatives)

# --- 5. 최종 결과 저장 ---
print("\n5. 최종 GC-Matched Negative 파일 저장 중...")
with open(FINAL_NEG_FASTA, "w") as f_fa, open(FINAL_NEG_BED, "w") as f_bed:
    for header, seq, bed_info in matched_negatives:
        f_fa.write(f"{header}\n{seq}\n")
        f_bed.write(f"{bed_info}\n")

print(f"\n🎉 완벽한 GC-Matched Negative Set 생성이 완료되었습니다!")
print(f"   -> 생성된 Negative 서열 개수: {len(matched_negatives)} (목표: {pos_count})")
print(f"📍 최종 FASTA 위치: {FINAL_NEG_FASTA}")