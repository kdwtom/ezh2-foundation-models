import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
import glob
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

# ============================================================
# 0. Hugging Face Registry & DNABERT-2 Hotfix (Monkey-patch)
# ============================================================
import transformers.models.auto.auto_factory as auto_factory
original_register = auto_factory._BaseAutoModelClass.register

def bypass_register(cls, config_class, model_class, exist_ok=False):
    if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
        model_class.config_class = config_class
    return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)
auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)

# 🔥 [핵심 추가] Triton Flash Attention 에러 및 Meta 장치 에러 원천 차단
hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
search_pattern = os.path.join(hf_home, "modules", "transformers_modules", "zhihan1996", "**", "bert_layers.py")

for file_path in glob.glob(search_pattern, recursive=True):
    with open(file_path, "r") as f:
        content = f.read()

    patched = False

    # [치료 1] Meta Tensor 에러 방지 (ALiBi 버그 치료)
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

    # [치료 2] Triton Flash Attention 에러 방지 (기본 Attention 강제 사용)
    if "flash_attn_qkvpacked_func is None" in content:
        content = content.replace("flash_attn_qkvpacked_func is None", "True")
        patched = True

    if patched:
        with open(file_path, "w") as f:
            f.write(content)
        print(f"🔧 [Hotfix] DNABERT-2 코드 패치 완료: {file_path}")

# 환경 변수로 토크나이저 병렬처리 끄기 (경고 메시지 방지)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================================
# 1. 경로 설정 및 모델/토크나이저 로드
# ============================================================
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
BEST_MODEL_DIR = "../models/dnabert2_baseline/best_model" 
TEST_CSV_PATH = "../data/processed/seq_512/test.csv"
OUTPUT_PLOT_PATH = "../models/dnabert2_baseline/evaluation_plots.png"

print("📦 Loading Tokenizer and Best Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(BEST_MODEL_DIR, trust_remote_code=True)

# ============================================================
# 2. Test 데이터셋 로드 및 토큰화
# ============================================================
print("📊 Loading and tokenizing Test dataset...")
df_test = pd.read_csv(TEST_CSV_PATH)
test_dataset = Dataset.from_pandas(df_test)

def tokenize_fn(examples):
    return tokenizer(examples["sequence"], padding="max_length", truncation=True, max_length=512)

test_dataset = test_dataset.map(tokenize_fn, batched=True, remove_columns=["chromosome", "sequence"])
test_dataset.set_format("torch")

# ============================================================
# 3. 모델 추론 (Trainer 활용)
# ============================================================
print("🚀 Running inference on Test set...")
args = TrainingArguments(
    output_dir="./tmp",
    per_device_eval_batch_size=32, 
    dataloader_num_workers=4,
    report_to="none" 
)
trainer = Trainer(model=model, args=args)

predictions = trainer.predict(test_dataset)
logits = predictions.predictions

if isinstance(logits, tuple):
    logits = logits[0]
    
labels = predictions.label_ids

probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
pos_probs = probs[:, 1]

# ============================================================
# 4. 평가 지표 계산 및 시각화 
# ============================================================
print("🎨 Drawing plots...")
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# --- [Plot 1] ROC Curve ---
fpr, tpr, _ = roc_curve(labels, pos_probs)
roc_auc = auc(fpr, tpr)

axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[0].set_xlim([0.0, 1.0])
axes[0].set_ylim([0.0, 1.05])
axes[0].set_xlabel('False Positive Rate (FPR)', fontweight='bold')
axes[0].set_ylabel('True Positive Rate (TPR)', fontweight='bold')
axes[0].set_title('Receiver Operating Characteristic (ROC)', fontweight='bold', fontsize=14)
axes[0].legend(loc="lower right")

# --- [Plot 2] Precision-Recall Curve ---
precision, recall, _ = precision_recall_curve(labels, pos_probs)
pr_auc = average_precision_score(labels, pos_probs)
baseline = len(labels[labels == 1]) / len(labels)

axes[1].plot(recall, precision, color='forestgreen', lw=2, label=f'PR curve (AUPRC = {pr_auc:.4f})')
axes[1].plot([0, 1], [baseline, baseline], color='navy', lw=2, linestyle='--', label=f'Baseline ({baseline:.2f})')
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel('Recall', fontweight='bold')
axes[1].set_ylabel('Precision', fontweight='bold')
axes[1].set_title('Precision-Recall Curve', fontweight='bold', fontsize=14)
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig(OUTPUT_PLOT_PATH, dpi=300, bbox_inches='tight')
print(f"🎉 Plot successfully saved to: {OUTPUT_PLOT_PATH}")