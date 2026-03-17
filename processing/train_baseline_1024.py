import os
import torch
import numpy as np
import pandas as pd
from datasets import Dataset
import re
import glob
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score

# ============================================================
# 0. 안정성 환경 세팅 (🔥 중요)
# ============================================================
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["FLASH_ATTENTION_FORCE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

# ============================================================
# 1. 기본 설정
# ============================================================
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"

# DATA_DIR = os.path.join("..", "data", "processed", "seq_512")
SEQ_LEN = 1024

DATA_DIR = os.path.join("..", "data", "processed", f"seq_{SEQ_LEN}_gcdecile")

OUTPUT_DIR = os.environ.get(
    "OUTPUT_SCRATCH",
    os.path.join("..", "models", "dnabert2_1024_gcdecile", f"seq_{SEQ_LEN}")
)

MAX_LEN = SEQ_LEN
BATCH_SIZE = 8
GRAD_ACCUM = 4
LR = 3e-5
EPOCHS = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. 데이터 로드 & 토큰화
# ============================================================
print("📦 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    revision=REVISION,
    trust_remote_code=True
)

def load_and_tokenize(path):
    df = pd.read_csv(path)
    dataset = Dataset.from_pandas(df)

    def tokenize_fn(examples):
        return tokenizer(
            examples["sequence"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN
        )

    dataset = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=["chromosome", "sequence"]
    )

    dataset.set_format("torch")
    return dataset

print("📊 Tokenizing datasets...")
train_dataset = load_and_tokenize(os.path.join(DATA_DIR, "train.csv"))
val_dataset   = load_and_tokenize(os.path.join(DATA_DIR, "val.csv"))
test_dataset  = load_and_tokenize(os.path.join(DATA_DIR, "test.csv"))

# ============================================================
# 3. Metric 정의
# ============================================================
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    
    # 🔥 핵심 추가: 모델이 다중 출력(Tuple)을 반환할 경우 첫 번째 값(Logits)만 가져옵니다.
    if isinstance(predictions, tuple):
        predictions = predictions[0]
        
    # Warning을 방지하기 위해 단일 numpy array를 텐서로 변환
    logits = torch.tensor(predictions)
    probs = torch.nn.functional.softmax(logits, dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    pos_probs = probs[:, 1]

    return {
        "accuracy": accuracy_score(labels, preds),
        "auroc": roc_auc_score(labels, pos_probs),
        "auprc": average_precision_score(labels, pos_probs),
    }
# ============================================================
# 3.5. Hugging Face Registry & DNABERT-2 Hotfix (🔥 핵심)
# ============================================================
print("🔧 Applying Hugging Face Registry Monkey-patch & DNABERT-2 Hotfix...")
import transformers.models.auto.auto_factory as auto_factory

original_register = auto_factory._BaseAutoModelClass.register

def bypass_register(cls, config_class, model_class, exist_ok=False):
    if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
        model_class.config_class = config_class
    return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)

auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)

# 허깅페이스 캐시 내의 꼬여버린 DNABERT-2 코드를 찾아 수술합니다.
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

    # [치료 2] Triton Flash Attention 에러 원천 차단 (PyTorch Standard Attention 강제 사용)
    # 코드의 조건을 무조건 True로 만들어 에러 덩어리인 triton 파일을 아예 실행하지 않게 만듭니다.
    if "flash_attn_qkvpacked_func is None" in content:
        content = content.replace("flash_attn_qkvpacked_func is None", "True")
        patched = True

    if patched:
        with open(file_path, "w") as f:
            f.write(content)
        print(f"   🔧 [Hotfix] DNABERT-2 코드 패치 완료: {file_path}")

# ============================================================
# 4. 모델 로드
# ============================================================
print("🧠 Loading DNABERT-2 model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    revision=REVISION,
    trust_remote_code=True,
    num_labels=2,
    low_cpu_mem_usage=False
)

print("✅ Model loaded successfully!")

# ============================================================
# 5. TrainingArguments
# ============================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=LR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    eval_accumulation_steps=20,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="auroc",
    greater_is_better=True,
    fp16=True,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=50,
    dataloader_num_workers=4,
)

# ============================================================
# 6. Trainer
# ============================================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

print("\n🚀 Training start...")
trainer.train()

# ============================================================
# 7. Test 평가
# ============================================================
print("\n📈 Evaluating on test set...")
results = trainer.evaluate(test_dataset)

print(
    f"AUROC={results['eval_auroc']:.4f} | "
    f"AUPRC={results['eval_auprc']:.4f} | "
    f"ACC={results['eval_accuracy']:.4f}"
)

trainer.save_model(os.path.join(OUTPUT_DIR, "best_model"))

print("🎉 Training complete!")