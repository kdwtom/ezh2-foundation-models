# import hashlib
# # --- 💉 FIPS 백신 코드 (HPC 환경의 MD5 충돌 방지) ---
# original_md5 = hashlib.md5
# def fips_md5(*args, **kwargs):
#     kwargs.setdefault('usedforsecurity', False)
#     return original_md5(*args, **kwargs)
# hashlib.md5 = fips_md5
# ---------------------------------------------------

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModel,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from transformers.modeling_outputs import SequenceClassifierOutput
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

SEQ_LEN = 1024
MODEL_NAME = "JadenLong/MutBERT"
DATA_DIR = os.path.join("..", "data", "processed", f"seq_{SEQ_LEN}_gcdecile")
OUTPUT_DIR = os.environ.get(
    "OUTPUT_SCRATCH",
    os.path.join("..", "models", "mutbert_1024_gcdecile", f"seq_{SEQ_LEN}")
)



MAX_LEN = SEQ_LEN
BATCH_SIZE = 8       # MutBERT도 우선 8로 세팅 후 Grad Accumulation 적용
GRAD_ACCUM = 4
LR = 3e-5
EPOCHS = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. 데이터 로드 & 토큰화
# ============================================================
print("📦 Loading MutBERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
VOCAB_SIZE = len(tokenizer)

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
    
    if isinstance(predictions, tuple):
        predictions = predictions[0]
        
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
# 4. 🔥 MutBERT 전용 커스텀 모델 Wrapper 
# ============================================================
print("🧠 Loading MutBERT Custom Model...")

class MutBERTForSequenceClassification(nn.Module):
    def __init__(self, model_name, vocab_size, num_labels=2):
        super().__init__()
        # 1. 원본 MutBERT 뼈대 로드
        self.mutbert = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.vocab_size = vocab_size
        # 2. 분류기(Classifier Head) 부착 (Hidden size는 보통 768)
        hidden_size = self.mutbert.config.hidden_size if hasattr(self.mutbert, "config") else 768
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        # [Step 1] 정수형 토큰을 MutBERT가 좋아하는 One-hot Float 벡터로 변환
        mut_inputs = F.one_hot(input_ids, num_classes=self.vocab_size).float()
        
        # [Step 2] 모델 통과
        outputs = self.mutbert(mut_inputs)
        last_hidden_state = outputs.last_hidden_state if hasattr(outputs, 'last_hidden_state') else outputs[0]
        
        # [Step 3] Mean Pooling (문장 전체의 의미를 압축)
        if attention_mask is not None:
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            pooled_output = sum_embeddings / sum_mask
        else:
            pooled_output = torch.mean(last_hidden_state, dim=1)
            
        # [Step 4] 분류기를 통해 긍정/부정(Logits) 예측
        logits = self.classifier(pooled_output)
        
        # [Step 5] 정답(Labels)이 주어지면 Loss 계산 (Trainer 호환성)
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            
        return SequenceClassifierOutput(loss=loss, logits=logits)

# 커스텀 모델 인스턴스화
model = MutBERTForSequenceClassification(MODEL_NAME, VOCAB_SIZE)
print("✅ MutBERT Model loaded successfully!")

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
    eval_accumulation_steps=20,             # GPU OOM 방지
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="auroc",
    greater_is_better=True,
    fp16=True,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=50,
    dataloader_num_workers=4,
    remove_unused_columns=False  # 🔥 커스텀 모델 사용 시 필수 옵션 (Trainer가 input을 맘대로 삭제하지 못하게 함)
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

print("\n🚀 MutBERT Training start...")
trainer.train()

# ============================================================
# 7. Test 평가
# ============================================================
print("\n📈 Evaluating MutBERT on test set...")
results = trainer.evaluate(test_dataset)

print(
    f"AUROC={results['eval_auroc']:.4f} | "
    f"AUPRC={results['eval_auprc']:.4f} | "
    f"ACC={results['eval_accuracy']:.4f}"
)

# 커스텀 모델 저장 (전체 껍데기 저장)
torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_mutbert_weights.pt"))
print(f"🎉 MutBERT Training complete! Weights saved to {OUTPUT_DIR}")