import os
import random
import pandas as pd

# --- 경로 설정 ---
SEQ_LEN = 512
WORK_DIR = os.path.join("..", "data", "processed", f"seq_{SEQ_LEN}_gcdecile")

POS_FASTA = os.path.join(WORK_DIR, f"positive_{SEQ_LEN}bp.fasta")
# NEG_FASTA = os.path.join(WORK_DIR, "gc_matched_negative.fasta")
NEG_FASTA = os.path.join(WORK_DIR, "gc_decile_negative.fasta")

# --- 염색체 분할(Hold-out) 전략 ---
# 생물학적 데이터 누수(Data Leakage)를 막기 위해 염색체별로 나눕니다.
VAL_CHROMS = {"chr7", "chr10"}
TEST_CHROMS = {"chr8", "chr9"}
# 나머지는 모두 TRAIN으로 들어갑니다.

def parse_fasta(fasta_file, label):
    """FASTA 파일을 읽어 [{'chromosome': chr, 'sequence': seq, 'label': label}] 형태로 반환"""
    records = []
    with open(fasta_file, "r") as f:
        lines = f.readlines()
        for i in range(0, len(lines), 2):
            header = lines[i].strip()
            seq = lines[i+1].strip()
            
            # FASTA 헤더 예시: >chr1:1000-1512 -> 여기서 'chr1'만 추출
            chrom = header.split(":")[0].replace(">", "")
            
            records.append({
                "chromosome": chrom,
                "sequence": seq.upper(),
                "label": label
            })
    return records

print("1. FASTA 파일 파싱 중...")
pos_records = parse_fasta(POS_FASTA, 1)  # 정답 (1)
neg_records = parse_fasta(NEG_FASTA, 0)  # 오답 (0)

print(f"   -> Positive: {len(pos_records)}개, Negative: {len(neg_records)}개")

# --- 2. 1:1 데이터 밸런싱 ---
min_len = min(len(pos_records), len(neg_records))
print(f"\n2. 완벽한 1:1 학습을 위해 각각 {min_len}개로 밸런싱 중...")

random.seed(42) # 재현성을 위한 시드 고정
pos_records = random.sample(pos_records, min_len)
neg_records = random.sample(neg_records, min_len)

all_records = pos_records + neg_records

# --- 3. 염색체 기준 분할 (Train/Val/Test) ---
print("\n3. 염색체 기준(Chromosome Hold-out) 분할 중...")
train_data, val_data, test_data = [], [], []

for record in all_records:
    chrom = record["chromosome"]
    if chrom in TEST_CHROMS:
        test_data.append(record)
    elif chrom in VAL_CHROMS:
        val_data.append(record)
    else:
        train_data.append(record)

# --- 4. CSV 저장 (무작위 셔플링 포함) ---
print("\n4. 최종 CSV 파일 저장 중...")
# 순서가 학습에 영향을 주지 않도록 각각 한 번 더 섞어줍니다 (frac=1)
pd.DataFrame(train_data).sample(frac=1, random_state=42).to_csv(os.path.join(WORK_DIR, "train.csv"), index=False)
pd.DataFrame(val_data).sample(frac=1, random_state=42).to_csv(os.path.join(WORK_DIR, "val.csv"), index=False)
pd.DataFrame(test_data).sample(frac=1, random_state=42).to_csv(os.path.join(WORK_DIR, "test.csv"), index=False)

print("\n🎉 모든 데이터 준비가 완벽하게 끝났습니다!")
print(f"📍 Train Set : {len(train_data)}개 (염색체 나머지, X, Y)")
print(f"📍 Val Set   : {len(val_data)}개 (염색체 7, 10)")
print(f"📍 Test Set  : {len(test_data)}개 (염색체 8, 9)")