import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput
from datasets import Dataset
from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    roc_curve, precision_recall_curve, silhouette_score
)
import umap.umap_ as umap

# ============================================================
# 1. 설정
# ============================================================

SEQ_LEN = 1024

MODEL_NAME = "JadenLong/MutBERT"
WEIGHTS_PATH = "../models/mutbert/best_mutbert_weights.pt"
TEST_CSV_PATH = f"../data/processed/seq_{SEQ_LEN}_gcdecile/test.csv"
OUTPUT_DIR = f"../models/mutbert_{SEQ_LEN}_gcdecile"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_LEN = SEQ_LEN
BATCH_SIZE = 8
SAMPLE_SIZE = 1500

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# ============================================================
# 2. 학습 때 쓴 것과 동일한 커스텀 모델 클래스 정의
# ============================================================
class MutBERTForSequenceClassification(nn.Module):
    def __init__(self, model_name, vocab_size, num_labels=2):
        super().__init__()
        self.mutbert = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.vocab_size = vocab_size
        hidden_size = self.mutbert.config.hidden_size if hasattr(self.mutbert, "config") else 768
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        mut_inputs = F.one_hot(input_ids, num_classes=self.vocab_size).float()
        outputs = self.mutbert(mut_inputs)
        last_hidden_state = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]

        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask
        else:
            pooled_output = torch.mean(last_hidden_state, dim=1)

        logits = self.classifier(pooled_output)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits.view(-1, 2), labels.view(-1))

        return SequenceClassifierOutput(loss=loss, logits=logits)

    def get_embeddings(self, input_ids, attention_mask):
        """UMAP용 임베딩 추출 (pooled_output 반환)"""
        with torch.no_grad():
            mut_inputs = F.one_hot(input_ids, num_classes=self.vocab_size).float()
            outputs = self.mutbert(mut_inputs)
            last_hidden_state = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]

            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask
        return pooled_output  # [Batch, 768]

# ============================================================
# 3. 토크나이저 & 모델 로드
# ============================================================
print("📦 Loading Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
VOCAB_SIZE = len(tokenizer)

print("🧠 Loading MutBERT weights...")
model = MutBERTForSequenceClassification(MODEL_NAME, VOCAB_SIZE)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model.to(device)
model.eval()
print("✅ Model loaded!")

# ============================================================
# 4. 테스트 데이터 로드
# ============================================================
print("📊 Loading test data...")
df_test = pd.read_csv(TEST_CSV_PATH)
if len(df_test) > SAMPLE_SIZE:
    df_test = df_test.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)

sequences = df_test["sequence"].tolist()
true_labels = df_test["label"].to_numpy()
print(f"✅ Samples: {len(sequences)}")

# ============================================================
# 5. Logits & Embeddings 추출
# ============================================================
print("🚀 Extracting logits and embeddings...")
all_logits = []
all_embeddings = []

for i in tqdm(range(0, len(sequences), BATCH_SIZE)):
    batch_seqs = sequences[i : i + BATCH_SIZE]

    inputs = tokenizer(
        batch_seqs,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        # Logits
        outputs = model(**inputs)
        all_logits.append(outputs.logits.cpu().numpy())

        # Embeddings (mean pooled)
        emb = model.get_embeddings(inputs["input_ids"], inputs["attention_mask"])
        all_embeddings.append(emb.cpu().numpy())

logits_array = np.vstack(all_logits)          # [N, 2]
embeddings = np.vstack(all_embeddings)         # [N, 768]
probs_array = torch.softmax(torch.tensor(logits_array), dim=1).numpy()
pred_labels = np.argmax(probs_array, axis=1)
pos_probs = probs_array[:, 1]

print(f"📊 Logits: {logits_array.shape}, Embeddings: {embeddings.shape}")

# ============================================================
# 6. 평가 지표 출력
# ============================================================
auroc = roc_auc_score(true_labels, pos_probs)
auprc = average_precision_score(true_labels, pos_probs)
acc   = accuracy_score(true_labels, pred_labels)
sil   = silhouette_score(embeddings, true_labels, metric='cosine')

print("\n" + "="*45)
print(f"  AUROC    : {auroc:.4f}")
print(f"  AUPRC    : {auprc:.4f}")
print(f"  Accuracy : {acc:.4f}")
print(f"  Silhouette (cosine): {sil:.4f}")
print("="*45)

# ============================================================
# 7. 전체 시각화 (2x2 그리드)
# ============================================================
print("🎨 Drawing plots...")
sns.set_theme(style="white", context="talk")
fig, axes = plt.subplots(2, 2, figsize=(18, 14))
fig.suptitle("MutBERT — Full Evaluation (Test Set)", fontsize=20, fontweight="bold", y=1.01)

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
emb_2d = reducer.fit_transform(embeddings)

ax.scatter(emb_2d[neg_mask, 0], emb_2d[neg_mask, 1],
           c="#3498db", s=15, alpha=0.6, label="Negative", edgecolors="none")
ax.scatter(emb_2d[pos_mask, 0], emb_2d[pos_mask, 1],
           c="#e67e22", s=15, alpha=0.6, label="Positive", edgecolors="none")
ax.set_xlabel("UMAP-1", fontweight="bold")
ax.set_ylabel("UMAP-2", fontweight="bold")
ax.set_title(f"UMAP (Silhouette={sil:.4f})", fontweight="bold")
ax.legend(fontsize=10)

plt.tight_layout()
out_path = os.path.join(OUTPUT_DIR, "mutbert_full_eval.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"🎉 Saved to: {out_path}")