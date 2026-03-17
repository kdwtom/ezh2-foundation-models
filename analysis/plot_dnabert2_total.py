import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
from tqdm import tqdm
import glob
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    roc_curve, precision_recall_curve, silhouette_score
)
import umap.umap_ as umap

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
        print(f"🔧 [Hotfix] DNABERT-2 patch applied: {file_path}")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================================
# 1. 경로 설정
# ============================================================
SEQ_LEN = 512

MODEL_NAME     = "zhihan1996/DNABERT-2-117M"
BEST_MODEL_DIR = f"../models/dnabert2_{SEQ_LEN}_gcdecile/best_model"
TEST_CSV_PATH  = f"../data/processed/seq_{SEQ_LEN}_gcdecile/test.csv"
OUTPUT_DIR     = f"../models/dnabert2_{SEQ_LEN}_gcdecile"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SAMPLE_SIZE = 1500

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# ============================================================
# 2. 토크나이저 & 모델 로드
# ============================================================
print("📦 Loading Tokenizer and Best Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(
    BEST_MODEL_DIR,
    trust_remote_code=True,
    output_hidden_states=True   # hidden states 추출을 위해 모델 로드 시 설정
).to(device)
model.eval()

# ============================================================
# 3. 테스트 데이터 로드
# ============================================================
print("📊 Loading Test dataset...")
df_test = pd.read_csv(TEST_CSV_PATH)
if len(df_test) > SAMPLE_SIZE:
    df_test = df_test.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)

sequences  = df_test["sequence"].tolist()
true_labels = df_test["label"].to_numpy()
print(f"✅ Samples: {len(sequences)}")

# ============================================================
# 4. Logits & Embeddings 추출
# ============================================================
print("🚀 Extracting logits and embeddings...")

def mean_pooling_2d(hidden_2d, mask_1d):
    """
    DNABERT-2 unpad 구조에 맞춘 mean pooling
    hidden_2d : [SeqLen, 768]  (배치 차원 없음)
    mask_1d   : [SeqLen]
    returns   : [768]
    """
    mask_expanded = mask_1d.unsqueeze(-1).float()            # [SeqLen, 1]
    sum_emb  = torch.sum(hidden_2d * mask_expanded, dim=0)  # [768]
    sum_mask = torch.clamp(mask_expanded.sum(dim=0), min=1e-9)
    return sum_emb / sum_mask                                # [768]

all_logits     = []
all_embeddings = []

# ⚠️ DNABERT-2 unpad 구조로 인해 batch_size=1 고정
for i in tqdm(range(len(sequences))):
    inputs = tokenizer(
        [sequences[i]],
        padding="max_length",
        truncation=True,
        max_length=SEQ_LEN,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # Logits: [1, 2] → squeeze → [2]
    all_logits.append(outputs.logits.squeeze(0).cpu().numpy())

    # Embeddings: last hidden state [SeqLen, 768] (배치 차원 squeeze)
    last_hidden = outputs.hidden_states[-1].squeeze(0)  # [SeqLen, 768]
    mask        = inputs["attention_mask"].squeeze(0)   # [SeqLen]
    emb         = mean_pooling_2d(last_hidden, mask)    # [768]
    all_embeddings.append(emb.cpu().numpy())

logits_array = np.vstack(all_logits)      # [N, 2]
embeddings   = np.vstack(all_embeddings)  # [N, 768]
probs_array  = torch.softmax(torch.tensor(logits_array), dim=1).numpy()
pred_labels  = np.argmax(probs_array, axis=1)
pos_probs    = probs_array[:, 1]

print(f"📊 Logits: {logits_array.shape}, Embeddings: {embeddings.shape}")

# ============================================================
# 5. 평가 지표 출력
# ============================================================
auroc = roc_auc_score(true_labels, pos_probs)
auprc = average_precision_score(true_labels, pos_probs)
acc   = accuracy_score(true_labels, pred_labels)
sil   = silhouette_score(embeddings, true_labels, metric='cosine')

print("\n" + "="*45)
print(f"  AUROC              : {auroc:.4f}")
print(f"  AUPRC              : {auprc:.4f}")
print(f"  Accuracy           : {acc:.4f}")
print(f"  Silhouette (cosine): {sil:.4f}")
print("="*45)

# ============================================================
# 6. 시각화 (2x2 그리드)
# ============================================================
print("🎨 Drawing plots...")
sns.set_theme(style="white", context="talk")

fig, axes = plt.subplots(2, 2, figsize=(18, 14))
fig.suptitle(f"DNABERT-2 — Full Evaluation (Test Set) - {SEQ_LEN}bp", fontsize=20, fontweight="bold", y=1.01)

neg_mask = true_labels == 0
pos_mask = true_labels == 1

# --- [1,1] ROC Curve ---
ax = axes[0, 0]
fpr, tpr, _ = roc_curve(true_labels, pos_probs)
ax.plot(fpr, tpr, color="#e67e22", lw=2, label=f"ROC curve (AUC = {auroc:.4f})")
ax.plot([0,1],[0,1], "k--", lw=1.2)
ax.set_xlabel("False Positive Rate", fontweight="bold")
ax.set_ylabel("True Positive Rate", fontweight="bold")
ax.set_title("ROC Curve", fontweight="bold")
ax.legend()

# --- [1,2] PR Curve ---
ax = axes[0, 1]
precision, recall, _ = precision_recall_curve(true_labels, pos_probs)
baseline = true_labels.mean()
ax.plot(recall, precision, color="#27ae60", lw=2, label=f"PR curve (AUPRC = {auprc:.4f})")
ax.axhline(baseline, color="navy", linestyle="--", lw=1.2, label=f"Baseline ({baseline:.2f})")
ax.set_xlabel("Recall", fontweight="bold")
ax.set_ylabel("Precision", fontweight="bold")
ax.set_title("Precision-Recall Curve", fontweight="bold")
ax.legend()

# --- [2,1] Logits Scatter ---
ax = axes[1, 0]
ax.scatter(logits_array[neg_mask, 0], logits_array[neg_mask, 1],
           c="#3498db", s=15, alpha=0.5, label="Negative", edgecolors="none")
ax.scatter(logits_array[pos_mask, 0], logits_array[pos_mask, 1],
           c="#e67e22", s=15, alpha=0.5, label="Positive", edgecolors="none")
lim = abs(logits_array).max() * 1.1
ax.plot([-lim, lim], [-lim, lim], "k--", lw=1.2, label="Decision boundary")
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("Logit (Negative class)", fontweight="bold")
ax.set_ylabel("Logit (Positive class)", fontweight="bold")
ax.set_title("Raw Logits Space", fontweight="bold")
ax.legend(fontsize=10); ax.set_aspect("equal")

# --- [2,2] UMAP ---
ax = axes[1, 1]
print("🌌 Running UMAP (768D -> 2D)...")
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
emb_2d  = reducer.fit_transform(embeddings)

ax.scatter(emb_2d[neg_mask, 0], emb_2d[neg_mask, 1],
           c="#3498db", s=15, alpha=0.6, label="Negative", edgecolors="none")
ax.scatter(emb_2d[pos_mask, 0], emb_2d[pos_mask, 1],
           c="#e67e22", s=15, alpha=0.6, label="Positive", edgecolors="none")
ax.set_xlabel("UMAP-1", fontweight="bold")
ax.set_ylabel("UMAP-2", fontweight="bold")
ax.set_title(f"UMAP (Silhouette={sil:.4f})", fontweight="bold")
ax.legend(fontsize=10)

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, f"dnabert2_full_eval_{SEQ_LEN}.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"🎉 Saved to: {out_path}")