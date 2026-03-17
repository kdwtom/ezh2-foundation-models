import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# 1. 설정
# ============================================================

SEQ_LEN = 1024

MODEL_NAME = "zhihan1996/DNABERT-2-117M"
BEST_MODEL_DIR = f"../models/dnabert2_{SEQ_LEN}_gcdecile/best_model"
TEST_CSV_PATH = f"../data/processed/seq_{SEQ_LEN}_gcdecile/test.csv"
OUTPUT_PATHDIR = f"../models/dnabert2_{SEQ_LEN}_gcdecile"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(
    BEST_MODEL_DIR, trust_remote_code=True
).to(device)
model.eval()

# ============================================================
# 2. 확신도 높은 Positive 샘플 선택
# ============================================================
df = pd.read_csv(TEST_CSV_PATH)
pos_seqs = df[df['label'] == 1]['sequence'].tolist()

print("🔍 Finding high-confidence positive sample...")
best_seq, best_prob = None, 0

for seq in pos_seqs[:20]:
    inputs = tokenizer(seq, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out = model(**inputs)
        prob = torch.softmax(out.logits, dim=-1)[0, 1].item()
    if prob > best_prob:
        best_prob = prob
        best_seq = seq

print(f"✅ Selected: P(Positive) = {best_prob:.4f}")
target_seq = best_seq

# ============================================================
# 3. Gradient x Input Saliency 계산
#    - embedding layer의 gradient를 구해서 토큰별 중요도 측정
# ============================================================
inputs = tokenizer(
    target_seq, return_tensors="pt", truncation=True, max_length=512
).to(device)

# embedding layer의 출력에 gradient를 흘리기 위해 hook 등록
embedding_output = None
embedding_grad = None

def forward_hook(module, input, output):
    global embedding_output
    embedding_output = output
    output.retain_grad()

def backward_hook(module, grad_input, grad_output):
    global embedding_grad
    embedding_grad = grad_output[0]

# DNABERT-2의 embedding layer에 hook 등록
emb_layer = model.bert.embeddings
fwd_hook = emb_layer.register_forward_hook(forward_hook)
bwd_hook = emb_layer.register_full_backward_hook(backward_hook)

# Forward + Backward
model.zero_grad()
outputs = model(**inputs)
# Positive 클래스(index 1) 점수에 대한 gradient 계산
score = outputs.logits[0, 1]
score.backward()

fwd_hook.remove()
bwd_hook.remove()

# Gradient x Input: [SeqLen, HiddenDim] -> L2 norm -> [SeqLen]
grad = embedding_grad[0].detach().cpu()        # [SeqLen, 768]
emb  = embedding_output[0].detach().cpu()      # [SeqLen, 768]
saliency = (grad * emb).norm(dim=-1).numpy()   # [SeqLen]

tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
seq_len = len(tokens)
saliency = saliency[:seq_len]

# 정규화 (0~1)
saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-9)

print(f"✅ Saliency vector: {saliency.shape}")

# ============================================================
# 4. 토큰별 GC content 계산
# ============================================================
gc_content = []
for tok in tokens:
    tok_clean = tok.replace('[', '').replace(']', '').replace('▁', '').replace('#', '')
    if len(tok_clean) > 0:
        gc = sum(1 for c in tok_clean.upper() if c in 'GC') / len(tok_clean)
    else:
        gc = 0
    gc_content.append(gc)
gc_content = np.array(gc_content[:seq_len])

# ============================================================
# 5. 시각화
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(20, 10),
                          gridspec_kw={'height_ratios': [3, 1, 1]})
fig.suptitle(f"DNABERT-2 Saliency — EZH2 Peak (P={best_prob:.3f}) - {SEQ_LEN}bp", 
             fontsize=15, fontweight='bold')

x = np.arange(seq_len)
threshold = np.percentile(saliency, 90)

# --- 상단: Saliency ---
ax1 = axes[0]
ax1.plot(x, saliency, color='#e67e22', linewidth=1.5, zorder=2)
ax1.fill_between(x, saliency, color='#e67e22', alpha=0.3, zorder=1)
ax1.fill_between(x, saliency, where=(saliency >= threshold),
                  color='#e74c3c', alpha=0.8, zorder=3,
                  label=f'Top 10% saliency (≥{threshold:.3f})')
ax1.axhline(threshold, color='#e74c3c', linestyle='--', linewidth=1, alpha=0.7)
ax1.set_ylabel("Saliency (Grad×Input)", fontweight='bold')
ax1.set_xlim(0, seq_len - 1)
ax1.set_title("Token Importance via Gradient × Input", fontweight='bold')
ax1.legend(fontsize=10)

# --- 중단: GC content ---
ax2 = axes[1]
ax2.bar(x, gc_content, color='#2ecc71', alpha=0.8, width=1.0)
ax2.set_ylabel("GC Content", fontweight='bold')
ax2.set_xlim(0, seq_len - 1)
ax2.set_ylim(0, 1)
ax2.set_title("GC Content per Token", fontweight='bold')

# --- 하단: Saliency × GC 상관 scatter ---
ax3 = axes[2]
ax3.scatter(gc_content, saliency, alpha=0.4, s=10, color='#8e44ad')
# 추세선
z = np.polyfit(gc_content, saliency, 1)
p = np.poly1d(z)
gc_sorted = np.sort(gc_content)
ax3.plot(gc_sorted, p(gc_sorted), 'r--', linewidth=1.5, label=f'Trend (slope={z[0]:.3f})')
ax3.set_xlabel("GC Content", fontweight='bold')
ax3.set_ylabel("Saliency", fontweight='bold')
ax3.set_title("GC Content vs Saliency Correlation", fontweight='bold')
ax3.legend(fontsize=10)

# 상관계수 출력
corr = np.corrcoef(gc_content, saliency)[0, 1]
ax3.text(0.02, 0.92, f"Pearson r = {corr:.3f}", transform=ax3.transAxes,
          fontsize=11, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

print(f"\n📊 Pearson correlation (GC vs Saliency): {corr:.4f}")

plt.tight_layout()
out_path = os.path.join(OUTPUT_PATHDIR, f"dnabert2_saliency_plot_{SEQ_LEN}.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight')
print(f"🎉 Saved to: {out_path}")