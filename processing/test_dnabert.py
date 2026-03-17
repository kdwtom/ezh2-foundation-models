


print("Start 0")

import torch

print("Start 1")

from transformers import AutoModel, AutoTokenizer
import transformers.models.auto.auto_factory as auto_factory

print("Start 2")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model_name = "zhihan1996/DNABERT-2-117M"


original_register = auto_factory._BaseAutoModelClass.register

def bypass_register(cls, config_class, model_class, exist_ok=False):
    # 모델의 설정(Config) 클래스 이름이 다를 경우 강제로 맞춰주어 에러를 방지합니다.
    if hasattr(model_class, "config_class") and model_class.config_class is not config_class:
        model_class.config_class = config_class
    return original_register.__func__(cls, config_class, model_class, exist_ok=exist_ok)

auto_factory._BaseAutoModelClass.register = classmethod(bypass_register)



tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)

print("모델 로드 완료")

dna_sequence = "ACGTAGCTAGCTAG"
inputs = tokenizer(dna_sequence, return_tensors="pt").to(device)
outputs = model(**inputs)

print(f"Output shape: {outputs[0].shape}")