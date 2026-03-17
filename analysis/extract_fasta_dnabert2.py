import os
import torch
import pandas as pd
from tqdm import tqdm
import glob
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# 0. DNABERT-2 Hotfix (Triton/Meta 에러 방지)
# ============================================================
import transformers.models.auto.auto_factory as auto_factory
original_register = auto_factory._BaseAutoModelClass.register

def bypass_register(cls, config_class, model_class, exist_ok=False):
    if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
        model_class.config_class = config_class
    return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)
auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)

hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
search_pattern = os.path.join(hf_home, "modules", "transformers_modules", "zhihan1996", "**", "bert_layers.py")
for file_path in glob.glob(search_pattern, recursive=True):
    with open(file_path, "r") as f:
        content = f.read()
    patched = False
    if "if slopes.device.type == 'meta':" not in content:
        pattern = r"(\s+)alibi = slopes\.unsqueeze\(1\)\.unsqueeze\(1\) \* -relative_position.*"
        replacement = (
            r"\1if slopes.device.type == 'meta':\n"
            r"\1    alibi = torch.empty(1, slopes.shape[0], relative_position.shape[0], relative_position.shape[1], device='meta')\n"
            r"\1else:\n"
            r"\1    alibi = slopes.unsqueeze(1).unsqueeze(1) * -relative_position.to(slopes.device)"
        )
        content = re.sub(pattern, replacement, content)
        patched = True
    if "flash_attn_qkvpacked_func is None" in content:
        content = content.replace("flash_attn_qkvpacked_func is None", "True")
        patched = True
    if patched:
        with open(file_path, "w") as f:
            f.write(content)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================================
# 1. 설정 및 모델 로드
# ============================================================
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
BEST_MODEL_DIR = "../models/dnabert2_baseline/best_model" 
TEST_CSV_PATH = "../data/processed/seq_512/test.csv"

# 저장될 FASTA 파일 경로 (Bash 스크립트와 동일)
POS_FASTA_PATH = "../data/processed/seq_512/dnabert2_high_conf_positive.fasta"
NEG_FASTA_PATH = "../data/processed/seq_512/dnabert2_high_conf_negative.fasta"

CONFIDENCE_THRESHOLD = 0.90  # 90% 이상의 확신을 가진 서열만 추출

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

print("📦 Loading Tokenizer and Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(BEST_MODEL_DIR, trust_remote_code=True).to(device)
model.eval()

# ============================================================
# 2. 데이터 추론 및 분류
# ============================================================
print("📊 Loading Test dataset...")
df_test = pd.read_csv(TEST_CSV_PATH)

high_conf_pos = []
high_conf_neg = []

batch_size = 16
print("🚀 Running Inference to extract high confidence sequences...")

# 전체 데이터를 훑으면서 확률을 계산합니다.
for i in tqdm(range(0, len(df_test), batch_size)):
    batch_df = df_test.iloc[i : i + batch_size]
    batch_seqs = batch_df["sequence"].tolist()
    batch_labels = batch_df["label"].tolist()
    
    inputs = tokenizer(batch_seqs, padding="max_length", truncation=True, max_length=512, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        # Logits를 0~1 사이의 확률값(Probability)으로 변환
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        
    for seq, label, prob in zip(batch_seqs, batch_labels, probs):
        prob_neg = prob[0]
        prob_pos = prob[1]
        
        # 실제 Peak(1) 이면서 모델이 90% 이상 확신한 경우
        if label == 1 and prob_pos >= CONFIDENCE_THRESHOLD:
            high_conf_pos.append(seq)
            
        # 실제 Non-Peak(0) 이면서 모델이 90% 이상 확신한 경우
        elif label == 0 and prob_neg >= CONFIDENCE_THRESHOLD:
            high_conf_neg.append(seq)

print(f"\n✅ Extracted {len(high_conf_pos)} Positive sequences and {len(high_conf_neg)} Negative sequences.")

# ============================================================
# 3. FASTA 파일로 저장
# ============================================================
def write_fasta(filepath, sequences, prefix):
    # 디렉토리 생성
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        for idx, seq in enumerate(sequences):
            f.write(f">{prefix}_{idx}\n{seq}\n")

print("💾 Saving sequences to FASTA format...")
write_fasta(POS_FASTA_PATH, high_conf_pos, "HighConf_Pos")
write_fasta(NEG_FASTA_PATH, high_conf_neg, "HighConf_Neg")

print(f"🎉 Success! Files saved to:\n- {POS_FASTA_PATH}\n- {NEG_FASTA_PATH}")