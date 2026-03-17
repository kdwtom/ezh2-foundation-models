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
from tqdm import tqdm
from sklearn.metrics import silhouette_score
import umap.umap_ as umap

# ============================================================
# 1. 설정
# ============================================================

SEQ_LEN = 1024

MODEL_NAME = "JadenLong/MutBERT"
WEIGHTS_PATH = f"../models/mutbert_{SEQ_LEN}_gcdecile/best_mutbert_weights.pt"
TEST_CSV_PATH = f"../data/processed/seq_{SEQ_LEN}_gcdecile/test.csv"
OUTPUT_PATH = f"../models/mutbert_{SEQ_LEN}_gcdecile/mutbert_zeroshot_vs_finetuned_umap_gcdecile_{SEQ_LEN}.png"

MAX_LEN = SEQ_LEN
BATCH_SIZE = 8
SAMPLE_SIZE = 1500

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# ============================================================
# 2. 커스텀 모델 클래스 정의
# ============================================================
class MutBERTForSequenceClassification(nn.Module):
    def __init__(self, model_name, vocab_size, num_labels=2):
        super().__init__()
        self.mutbert = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.vocab_size = vocab_size
        hidden_size = self.mutbert.config.hidden_size if hasattr(self.mutbert, "config") else 768
        self.classifier = nn.Linear(hidden_size, num_labels)

    def get_embeddings(self, input_ids, attention_mask):
        with torch.no_grad():
            one_hot = F.one_hot(input_ids, num_classes=self.vocab_size).float()
            outputs = self.mutbert(one_hot)
            last_hidden = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_emb = torch.sum(last_hidden * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return sum_emb / sum_mask  # [Batch, 768]

# ============================================================
# 3. 데이터 로드 (두 모델이 동일한 샘플 사용)
# ============================================================
print("📊 Loading test data...")
df_test = pd.read_csv(TEST_CSV_PATH)
if len(df_test) > SAMPLE_SIZE:
    df_test = df_test.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)

sequences = df_test["sequence"].tolist()
true_labels = df_test["label"].to_numpy()
print(f"✅ Samples: {len(sequences)}")

# ============================================================
# 4. 임베딩 추출 함수
# ============================================================
def extract_embeddings(model, is_base=False):
    """base 모델이면 is_base=True, fine-tuned wrapper면 False"""
    all_embeddings = []
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    VOCAB_SIZE = len(tokenizer)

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
            if is_base:
                one_hot = F.one_hot(inputs["input_ids"], num_classes=VOCAB_SIZE).float()
                outputs = model(one_hot)
                last_hidden = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
                mask_expanded = inputs["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
                sum_emb = torch.sum(last_hidden * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled = sum_emb / sum_mask
            else:
                pooled = model.get_embeddings(inputs["input_ids"], inputs["attention_mask"])

        all_embeddings.append(pooled.cpu().numpy())

    return np.vstack(all_embeddings)

# ============================================================
# 5. Zero-shot 임베딩 추출
# ============================================================
print("\n📦 Loading BASE MutBERT (zero-shot)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
VOCAB_SIZE = len(tokenizer)

base_model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True).to(device)
base_model.eval()

print("🚀 Extracting zero-shot embeddings...")
zeroshot_embeddings = extract_embeddings(base_model, is_base=True)
sil_zero = silhouette_score(zeroshot_embeddings, true_labels, metric='cosine')
print(f"✅ Zero-shot Silhouette: {sil_zero:.4f}")

# 메모리 절약을 위해 base 모델 해제
del base_model
torch.cuda.empty_cache()

# ============================================================
# 6. Fine-tuned 임베딩 추출
# ============================================================
print("\n🧠 Loading Fine-tuned MutBERT...")
finetuned_model = MutBERTForSequenceClassification(MODEL_NAME, VOCAB_SIZE).to(device)
finetuned_model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
finetuned_model.eval()

print("🚀 Extracting fine-tuned embeddings...")
finetuned_embeddings = extract_embeddings(finetuned_model, is_base=False)
sil_fine = silhouette_score(finetuned_embeddings, true_labels, metric='cosine')
print(f"✅ Fine-tuned Silhouette: {sil_fine:.4f}")

# ============================================================
# 7. UMAP 차원 축소
# ============================================================
print("\n🌌 Running UMAP for zero-shot...")
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
emb_2d_zero = reducer.fit_transform(zeroshot_embeddings)

print("🌌 Running UMAP for fine-tuned...")
emb_2d_fine = reducer.fit_transform(finetuned_embeddings)

# ============================================================
# 8. 시각화
# ============================================================
print("🎨 Drawing comparison plot...")
sns.set_theme(style="white", context="talk")
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle(f"MutBERT: Zero-Shot vs Fine-Tuned UMAP (SEQ_LEN={SEQ_LEN})", fontsize=20, fontweight="bold")

neg_mask = true_labels == 0
pos_mask = true_labels == 1
palette = {"neg": "#3498db", "pos": "#e67e22"}

for ax, emb_2d, sil, title in [
    (axes[0], emb_2d_zero, sil_zero, "Zero-Shot"),
    (axes[1], emb_2d_fine, sil_fine, "Fine-Tuned"),
]:
    ax.scatter(emb_2d[neg_mask, 0], emb_2d[neg_mask, 1],
               c=palette["neg"], s=15, alpha=0.6, label="Negative (Non-Peak)", edgecolors="none")
    ax.scatter(emb_2d[pos_mask, 0], emb_2d[pos_mask, 1],
               c=palette["pos"], s=15, alpha=0.6, label="Positive (Peak)", edgecolors="none")
    ax.set_xlabel("UMAP-1", fontweight="bold")
    ax.set_ylabel("UMAP-2", fontweight="bold")
    ax.set_title(f"{title}  (Silhouette = {sil:.4f})", fontweight="bold")
    ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
print(f"🎉 Saved to: {OUTPUT_PATH}")