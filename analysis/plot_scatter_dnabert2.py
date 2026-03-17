import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import torch.nn.functional as F

# ============================================================
# 1. 설정
# ============================================================
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
BEST_MODEL_DIR = "../models/dnabert2_baseline/best_model"
TEST_CSV_PATH = "../data/processed/seq_512/test.csv"
OUTPUT_PLOT_PATH = "../models/dnabert2_baseline/logits_scatter.png"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

# ============================================================
# 2. 모델 로드
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(
    BEST_MODEL_DIR,
    trust_remote_code=True
).to(device)
model.eval()

# ============================================================
# 3. 데이터 로드
# ============================================================
df_test = pd.read_csv(TEST_CSV_PATH)
SAMPLE_SIZE = 1500
if len(df_test) > SAMPLE_SIZE:
    df_test = df_test.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)

sequences = df_test["sequence"].tolist()
true_labels = df_test["label"].to_numpy()
print(f"✅ Samples: {len(sequences)}")

# ============================================================
# 4. Logits 추출
# ============================================================
print("🚀 Extracting Logits...")
all_logits = []

batch_size = 8
for i in tqdm(range(0, len(sequences), batch_size)):
    batch_seqs = sequences[i : i + batch_size]
    inputs = tokenizer(
        batch_seqs,
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # [Batch, 2]
        all_logits.append(logits.cpu().numpy())

logits_array = np.vstack(all_logits)  # [1500, 2]
probs_array = torch.softmax(torch.tensor(logits_array), dim=1).numpy()  # [1500, 2]

print(f"📊 Logits shape: {logits_array.shape}")

# ============================================================
# 5. Scatter Plot 그리기
# ============================================================
sns.set_theme(style="white", context="talk")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# --- Plot 1: Raw Logits 공간 ---
ax1 = axes[0]
neg_mask = true_labels == 0
pos_mask = true_labels == 1

ax1.scatter(logits_array[neg_mask, 0], logits_array[neg_mask, 1],
            c="#3498db", s=20, alpha=0.6, label="Negative (Non-Peak)", edgecolors="none")
ax1.scatter(logits_array[pos_mask, 0], logits_array[pos_mask, 1],
            c="#e67e22", s=20, alpha=0.6, label="Positive (Peak)", edgecolors="none")

# 결정 경계선 (logit_0 == logit_1 인 선, 즉 y=x)
lim = max(abs(logits_array).max() * 1.1, 1)
ax1.plot([-lim, lim], [-lim, lim], 'k--', linewidth=1.2, label="Decision boundary (logit0=logit1)")
ax1.set_xlim(-lim, lim)
ax1.set_ylim(-lim, lim)
ax1.set_xlabel("Logit (Negative class)", fontweight="bold")
ax1.set_ylabel("Logit (Positive class)", fontweight="bold")
ax1.set_title("Raw Logits Space", fontsize=15, fontweight="bold")
ax1.legend(fontsize=10)
ax1.set_aspect("equal")

# --- Plot 2: Softmax Probability (Positive 확률만) ---
ax2 = axes[1]
prob_pos = probs_array[:, 1]  # Positive 클래스 확률

ax2.scatter(np.arange(neg_mask.sum()), prob_pos[neg_mask],
            c="#3498db", s=15, alpha=0.5, label="Negative (Non-Peak)", edgecolors="none")
ax2.scatter(np.arange(pos_mask.sum()), prob_pos[pos_mask],
            c="#e67e22", s=15, alpha=0.5, label="Positive (Peak)", edgecolors="none")
ax2.axhline(0.5, color="black", linestyle="--", linewidth=1.2, label="Threshold = 0.5")

ax2.set_xlabel("Sample Index", fontweight="bold")
ax2.set_ylabel("P(Positive)", fontweight="bold")
ax2.set_title("Predicted Probability for Positive Class", fontsize=15, fontweight="bold")
ax2.legend(fontsize=10)
ax2.set_ylim(-0.05, 1.05)

plt.suptitle("Fine-Tuned DNABERT-2 — Decision Space (Test Set)", 
             fontsize=17, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT_PLOT_PATH, dpi=300, bbox_inches="tight")
print(f"🎉 Saved to: {OUTPUT_PLOT_PATH}")