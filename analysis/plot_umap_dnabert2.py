import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import glob
import re
from sklearn.metrics import silhouette_score
import umap.umap_ as umap  # UMAP 라이브러리

from transformers import AutoTokenizer, AutoModelForSequenceClassification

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
        print(f"🔧 [Hotfix] DNABERT-2 코드 패치 완료: {file_path}")

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================================
# 1. 경로 설정 및 모델/토크나이저 로드
# ============================================================

SEQ_LEN = 1024

MODEL_NAME = "zhihan1996/DNABERT-2-117M"
BEST_MODEL_DIR = f"../models/dnabert2_{SEQ_LEN}_gcdecile/best_model" 
TEST_CSV_PATH = f"../data/processed/seq_{SEQ_LEN}_gcdecile/test.csv"
OUTPUT_PLOT_PATH = f"../models/dnabert2_{SEQ_LEN}_gcdecile/umap_embeddings_MEAN_gcdecile.png"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Using device: {device}")

print("📦 Loading Tokenizer and Fine-tuned Model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
# 🔥 핵심: 임베딩(은닉 상태)을 추출하기 위해 output_hidden_states=True 옵션 켜기
model = AutoModelForSequenceClassification.from_pretrained(
    BEST_MODEL_DIR, 
    trust_remote_code=True,
    output_hidden_states=True 
).to(device)
model.eval()

# ============================================================
# 2. Test 데이터셋 로드 및 샘플링 확정
# ============================================================
print("📊 Loading Test dataset...")
df_test = pd.read_csv(TEST_CSV_PATH)

# 데이터가 너무 많으면 UMAP 연산이 오래 걸리고 점이 겹치므로 샘플링합니다.
# 1941개라면 그냥 다 쓰셔도 무방하지만, 안전을 위해 df 자체를 먼저 자릅니다.
SAMPLE_SIZE = 1500 
if len(df_test) > SAMPLE_SIZE:
    df_test = df_test.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)

# 💡 이제 sequences와 labels는 무조건 개수가 같습니다 (동일한 df에서 추출)
sequences = df_test["sequence"].tolist()
labels = df_test["label"].to_numpy()

print(f"✅ Total samples to process: {len(sequences)}")

# ============================================================
# 3. 모델을 통과시켜 임베딩(Embedding) 추출하기
# ============================================================
print("🚀 Extracting Embeddings from Fine-tuned Model...")





final_embeddings_list = []
final_labels_list = []

batch_size = 1  # DNABERT-2 unpad 구조 때문에 1로 고정

def max_pooling_2d(hidden_2d, mask_1d):
    """
    hidden_2d: [SeqLen, 768] - 배치 차원 없음
    mask_1d:   [SeqLen]
    returns:   [768]
    """
    mask_expanded = mask_1d.unsqueeze(-1).expand(hidden_2d.size()).float()  # [SeqLen, 768]
    hidden_clone = hidden_2d.clone()
    hidden_clone[mask_expanded == 0] = -1e9
    return torch.max(hidden_clone, dim=0)[0]  # [768]

def mean_pooling_2d(hidden_2d, mask_1d):
    """
    hidden_2d: [SeqLen, 768]
    mask_1d:   [SeqLen]
    returns:   [768]
    """
    mask_expanded = mask_1d.unsqueeze(-1).float()  # [SeqLen, 1]
    sum_emb = torch.sum(hidden_2d * mask_expanded, dim=0)  # [768]
    sum_mask = torch.clamp(mask_expanded.sum(dim=0), min=1e-9)
    return sum_emb / sum_mask  # [768]

for i in tqdm(range(0, len(sequences), batch_size)):
    batch_seqs = sequences[i : i + batch_size]
    batch_labels = labels[i : i + batch_size]

    inputs = tokenizer(
        batch_seqs,
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        last_hidden = outputs.hidden_states[-1]  # [512, 768]
        mask = inputs["attention_mask"][0]        # [512]

        if i == 0:
            print(f"\n🔍 last_hidden shape: {last_hidden.shape}")
            print(f"    mask shape: {mask.shape}")

        # max / mean 선택
        # emb = max_pooling_2d(last_hidden, mask)   # [768]
        emb = mean_pooling_2d(last_hidden, mask) # [768]

        if i == 0:
            print(f"    pooling 결과: {emb.shape}")

        final_embeddings_list.append(emb.cpu().numpy())
        final_labels_list.extend(batch_labels.tolist())

embeddings = np.vstack(final_embeddings_list)  # [1500, 768]
labels = np.array(final_labels_list)

print(f"\n📊 Final Check - Embeddings: {embeddings.shape}, Labels: {labels.shape}")
assert embeddings.shape == (len(sequences), 768)
print("✅ Shape 검증 통과!")
# ============================================================
# 4. UMAP 차원 축소 및 Silhouette Score 계산
# ============================================================
print("🌌 Running UMAP Dimensionality Reduction (768D -> 2D)...")
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
embedding_2d = reducer.fit_transform(embeddings)

print("🧮 Calculating Silhouette Score...")
# 실루엣 점수: 1에 가까울수록 군집화가 완벽하다는 뜻 (0 이하면 섞여 있다는 뜻)
sil_score = silhouette_score(embeddings, labels, metric='cosine')
print(f"✅ Silhouette Score: {sil_score:.4f}")

# ============================================================
# 5. 시각화 (Matplotlib & Seaborn)
# ============================================================
print("🎨 Drawing UMAP Plot...")
sns.set_theme(style="white", context="talk")
plt.figure(figsize=(10, 8))

# 산점도 그리기
scatter = sns.scatterplot(
    x=embedding_2d[:, 0], 
    y=embedding_2d[:, 1], 
    hue=labels,
    palette={0: "#3498db", 1: "#e67e22"},  # 파란색(Negative), 주황색(Positive)
    s=30, 
    alpha=0.7,
    edgecolor="none"
)

# 동료분 슬라이드와 비슷한 스타일로 꾸미기
plt.title("Fine-Tuned DNABERT-2 UMAP (Test Set)", fontsize=18, fontweight="bold", pad=20)
plt.xlabel("UMAP-1", fontweight="bold")
plt.ylabel("UMAP-2", fontweight="bold")

# 범례 이름 변경
handles, _ = scatter.get_legend_handles_labels()
plt.legend(handles, ["Negative (Non-Peak)", "Positive (Peak)"], title="Label", bbox_to_anchor=(1.05, 1), loc='upper left')

# 실루엣 점수 텍스트 추가
plt.text(1.05, 0.5, f"Silhouette score\n(grouped by label): {sil_score:.4f}", 
         transform=plt.gca().transAxes, fontsize=14, verticalalignment='center')

plt.tight_layout()
plt.savefig(OUTPUT_PLOT_PATH, dpi=300, bbox_inches='tight')
print(f"🎉 UMAP Plot successfully saved to: {OUTPUT_PLOT_PATH}")