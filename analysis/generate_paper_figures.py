"""
추가 분석 코드: Summary Bar Chart + Confusion Matrix + Attention Heatmap
========================================================================
논문 Figure용 고품질 그래프 생성
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns

OUTPUT_DIR = os.path.join("..", "data", "processed", "paper_figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. Summary Bar Chart: 4개 모델 AUROC/AUPRC 비교
# ============================================================
def plot_summary_bar():
    """논문 메인 결과 figure: 모델 × 서열 길이별 성능 비교"""

    # 전체 6개 실험 조건
    data = {
        'Model':    ['DNABERT-2', 'DNABERT-2', 'DNABERT-2', 'MutBERT', 'MutBERT', 'MutBERT'],
        'Condition':['512bp\n1% bin', '512bp\nDecile', '1024bp\nDecile',
                     '512bp\n1% bin', '512bp\nDecile', '1024bp\nDecile'],
        'AUROC':    [0.8133,  0.8055,  0.8369,  0.8100,  0.8176,  0.8329],
        'AUPRC':    [0.8069,  0.8301,  0.8635,  0.8098,  0.8456,  0.8581],
    }
    df = pd.DataFrame(data)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 색상: 연한→진한 (1%bin → decile512 → decile1024)
    dnabert_colors = ['#7BAFD4', '#4472C4', '#2F5597']
    mutbert_colors = ['#F4B183', '#ED7D31', '#C55A11']

    conditions = ['512bp\n1% bin', '512bp\nDecile', '1024bp\nDecile']
    x = np.arange(len(conditions))
    width = 0.35

    for ax_idx, (metric, ylabel) in enumerate([('AUROC', 'AUROC'), ('AUPRC', 'AUPRC')]):
        ax = axes[ax_idx]

        dnabert_vals = df[df['Model'] == 'DNABERT-2'][metric].values
        mutbert_vals = df[df['Model'] == 'MutBERT'][metric].values

        bars1 = ax.bar(x - width/2, dnabert_vals, width * 0.85,
                       color=dnabert_colors, edgecolor='white', linewidth=0.5,
                       label='DNABERT-2')
        bars2 = ax.bar(x + width/2, mutbert_vals, width * 0.85,
                       color=mutbert_colors, edgecolor='white', linewidth=0.5,
                       label='MutBERT')

        # 값 표시
        for bars in [bars1, bars2]:
            for bar in bars:
                val = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.003,
                       f'{val:.4f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(conditions, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(ylabel, fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0.78, 0.88)

        # 범례
        legend_patches = [
            mpatches.Patch(color='#4472C4', label='DNABERT-2'),
            mpatches.Patch(color='#ED7D31', label='MutBERT'),
        ]
        ax.legend(handles=legend_patches, loc='lower right', fontsize=9)

    plt.suptitle('Model Performance Comparison Across Conditions (Test Set: chr8, chr9)',
                fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    fig_path = os.path.join(OUTPUT_DIR, "summary_bar_chart.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Summary bar chart saved: {fig_path}")


# ============================================================
# 2. Confusion Matrix (Best Model: DNABERT-2 1024bp)
# ============================================================
def plot_confusion_matrix(test_csv_path, model_path):
    """
    Best model의 confusion matrix 생성
    test_csv_path: test.csv 경로
    model_path: 학습된 모델 경로
    """
    import re
    import glob
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import confusion_matrix, classification_report

    # 환경 설정
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["FLASH_ATTENTION_FORCE_DISABLE"] = "1"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"

    MODEL_NAME = "zhihan1996/DNABERT-2-117M"
    REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
    MAX_LEN = 1024
    BATCH_SIZE = 16

    # DNABERT-2 hotfix
    print("🔧 Applying DNABERT-2 hotfix...")
    import transformers.models.auto.auto_factory as auto_factory
    original_register = auto_factory._BaseAutoModelClass.register
    def bypass_register(cls, config_class, model_class, exist_ok=False):
        if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
            model_class.config_class = config_class
        return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)
    auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    for file_path in glob.glob(os.path.join(hf_home, "modules", "transformers_modules", "zhihan1996", "**", "bert_layers.py"), recursive=True):
        with open(file_path, "r") as f:
            content = f.read()
        if "flash_attn_qkvpacked_func is None" in content:
            content = content.replace("flash_attn_qkvpacked_func is None", "True")
            with open(file_path, "w") as f:
                f.write(content)

    # 데이터 로드
    print("📊 Loading test data...")
    df_test = pd.read_csv(test_csv_path)
    sequences = df_test['sequence'].tolist()
    labels = df_test['label'].values

    # 모델 로드
    print("🧠 Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, trust_remote_code=True, num_labels=2
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # 추론
    print("🔮 Running inference...")
    all_preds = []
    all_probs = []

    for i in range(0, len(sequences), BATCH_SIZE):
        batch = sequences[i:i+BATCH_SIZE]
        inputs = tokenizer(batch, padding="max_length", truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    # Confusion Matrix
    cm = confusion_matrix(labels, all_preds)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (a) Confusion Matrix heatmap
    ax = axes[0]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non-Peak', 'EZH2 Peak'],
                yticklabels=['Non-Peak', 'EZH2 Peak'],
                annot_kws={'size': 14})
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title('(a) Confusion Matrix\n(DNABERT-2, 1024bp, GC-Decile)', fontsize=12, fontweight='bold')

    # (b) Prediction probability distribution
    ax2 = axes[1]
    ax2.hist(all_probs[labels == 0], bins=50, alpha=0.6, color='steelblue',
            density=True, label='Non-Peak', edgecolor='white')
    ax2.hist(all_probs[labels == 1], bins=50, alpha=0.6, color='salmon',
            density=True, label='EZH2 Peak', edgecolor='white')
    ax2.axvline(0.5, color='black', linestyle='--', alpha=0.5, label='Threshold=0.5')
    ax2.set_xlabel('Predicted EZH2 Peak Probability', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('(b) Prediction Score Distribution', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved: {fig_path}")

    # Classification report
    report = classification_report(labels, all_preds, target_names=['Non-Peak', 'EZH2 Peak'])
    print(f"\n📊 Classification Report:\n{report}")

    return all_probs, all_preds, labels


# ============================================================
# 3. Attention Heatmap
# ============================================================
def plot_attention_heatmap(test_csv_path, model_path, n_samples=3):
    """
    EZH2 peak 서열에서 Gradient × Input saliency를 추출하여 heatmap으로 시각화.
    DNABERT-2는 커스텀 attention을 사용하여 output_attentions를 지원하지 않으므로
    Gradient × Input 방식을 사용.
    """
    import re
    import glob
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["FLASH_ATTENTION_FORCE_DISABLE"] = "1"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"

    MODEL_NAME = "zhihan1996/DNABERT-2-117M"
    REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
    MAX_LEN = 1024

    # DNABERT-2 hotfix
    import transformers.models.auto.auto_factory as auto_factory
    original_register = auto_factory._BaseAutoModelClass.register
    def bypass_register(cls, config_class, model_class, exist_ok=False):
        if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
            model_class.config_class = config_class
        return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)
    auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    for file_path in glob.glob(os.path.join(hf_home, "modules", "transformers_modules", "zhihan1996", "**", "bert_layers.py"), recursive=True):
        with open(file_path, "r") as f:
            content = f.read()
        if "flash_attn_qkvpacked_func is None" in content:
            content = content.replace("flash_attn_qkvpacked_func is None", "True")
            with open(file_path, "w") as f:
                f.write(content)

    # 데이터 로드
    df_test = pd.read_csv(test_csv_path)
    pos_samples = df_test[df_test['label'] == 1].head(n_samples * 10)

    # 모델 로드
    print("🧠 Loading model for saliency extraction...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, trust_remote_code=True, num_labels=2
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    # 높은 확률 positive 선택 (다양한 chromosome에서)
    selected = []
    used_chroms = set()
    for row_idx, row in pos_samples.iterrows():
        seq = row['sequence']
        chrom = row.get('chromosome', 'N/A')

        # 같은 chromosome에서 중복 선택 방지
        if chrom in used_chroms and len(selected) < n_samples - 1:
            continue

        inputs = tokenizer(seq, padding="max_length", truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            prob = torch.nn.functional.softmax(outputs.logits, dim=-1)[0, 1].item()
        if prob > 0.8:
            selected.append({
                'sequence': seq,
                'prob': prob,
                'chrom': chrom,
                'row_idx': row_idx,  # 원본 인덱스로 구분
            })
            used_chroms.add(chrom)
        if len(selected) >= n_samples:
            break

    # 다양한 chromosome이 부족하면 같은 chromosome도 허용
    if len(selected) < n_samples:
        for row_idx, row in pos_samples.iterrows():
            if row_idx in [s['row_idx'] for s in selected]:
                continue
            seq = row['sequence']
            inputs = tokenizer(seq, padding="max_length", truncation=True,
                              max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                prob = torch.nn.functional.softmax(outputs.logits, dim=-1)[0, 1].item()
            if prob > 0.8:
                selected.append({
                    'sequence': seq,
                    'prob': prob,
                    'chrom': row.get('chromosome', 'N/A'),
                    'row_idx': row_idx,
                })
            if len(selected) >= n_samples:
                break

    if len(selected) == 0:
        print("⚠️  No high-confidence positive samples found.")
        return

    # Gradient × Input saliency 추출 및 시각화
    fig, axes = plt.subplots(len(selected), 1, figsize=(16, 3.5 * len(selected)))
    if len(selected) == 1:
        axes = [axes]

    for idx, sample in enumerate(selected):
        seq = sample['sequence']
        prob = sample['prob']

        inputs = tokenizer(seq, padding="max_length", truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(device)

        # Gradient × Input via embedding hook
        # DNABERT-2는 inputs_embeds 직접 주입이 불안정하므로
        # embedding layer에 hook을 걸어서 gradient를 캡처
        model.zero_grad()
        embedding_output = {}

        def hook_fn(module, input, output):
            output.retain_grad()
            embedding_output['emb'] = output

        # word_embeddings가 아닌 전체 embeddings 모듈에 hook
        hook = model.bert.embeddings.register_forward_hook(hook_fn)

        outputs = model(**inputs)
        logits = outputs.logits
        pos_score = logits[0, 1]
        pos_score.backward()

        hook.remove()

        emb = embedding_output['emb'][0].detach()  # (seq_len, hidden_dim)
        grad = embedding_output['emb'].grad[0]     # (seq_len, hidden_dim)
        saliency = (grad * emb).abs().sum(dim=-1)   # (seq_len,)

        # padding 제거
        attention_mask = inputs['attention_mask'][0].cpu().numpy()
        valid_len = int(attention_mask.sum())
        saliency_valid = saliency[:valid_len].detach().cpu().numpy()

        # Normalize
        saliency_valid = saliency_valid / saliency_valid.max()

        ax = axes[idx]

        positions = np.arange(len(saliency_valid))
        ax.fill_between(positions, saliency_valid, alpha=0.5, color='steelblue')
        ax.plot(positions, saliency_valid, color='steelblue', linewidth=0.5, alpha=0.8)

        # Top 10% 강조
        threshold = np.percentile(saliency_valid, 90)
        high_mask = saliency_valid >= threshold
        ax.fill_between(positions, saliency_valid,
                       where=high_mask, alpha=0.8, color='red',
                       label=f'Top 10% (≥{threshold:.3f})')

        ax.axhline(threshold, color='red', linestyle='--', alpha=0.4, linewidth=0.8)

        ax.set_ylabel('Saliency\n(Grad×Input)', fontsize=10)
        ax.set_title(f'Sample {idx+1} ({sample["chrom"]}, idx={sample["row_idx"]}) — P(EZH2)={prob:.3f}',
                    fontsize=11, fontweight='bold')
        ax.set_xlim(0, len(saliency_valid))
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.2, axis='y')
        ax.legend(loc='upper right', fontsize=8)

        if idx == len(selected) - 1:
            ax.set_xlabel('Token Position', fontsize=11)

    plt.suptitle('DNABERT-2 Saliency Map (Gradient × Input) — EZH2 Peak Sequences (1024bp)',
                fontsize=13, fontweight='bold')
    plt.tight_layout()

    fig_path = os.path.join(OUTPUT_DIR, "saliency_heatmap.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saliency heatmap saved: {fig_path}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bar", "cm", "attn", "all"], default="all")
    parser.add_argument("--test_csv",
                        default="../data/processed/seq_1024_gcdecile/test.csv")
    parser.add_argument("--model_path",
                        default="../models/dnabert2_1024_gcdecile/best_model")
    args = parser.parse_args()

    if args.mode in ["bar", "all"]:
        print("\n" + "="*50)
        print("📊 1. Summary Bar Chart")
        print("="*50)
        plot_summary_bar()

    if args.mode in ["cm", "all"]:
        print("\n" + "="*50)
        print("📊 2. Confusion Matrix")
        print("="*50)
        if os.path.exists(args.test_csv) and os.path.exists(args.model_path):
            plot_confusion_matrix(args.test_csv, args.model_path)
        else:
            print(f"⚠️  Files not found:")
            print(f"   test_csv: {args.test_csv} (exists: {os.path.exists(args.test_csv)})")
            print(f"   model:    {args.model_path} (exists: {os.path.exists(args.model_path)})")

    if args.mode in ["attn", "all"]:
        print("\n" + "="*50)
        print("📊 3. Attention Heatmap")
        print("="*50)
        if os.path.exists(args.test_csv) and os.path.exists(args.model_path):
            plot_attention_heatmap(args.test_csv, args.model_path)
        else:
            print(f"⚠️  Files not found.")

    print("\n🎉 All figures saved to:", OUTPUT_DIR)