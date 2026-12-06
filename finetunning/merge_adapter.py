import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER = "../django-parser-lora"
OUTPUT = "./merged-django-parser"

base = AutoModelForCausalLM.from_pretrained(
    BASE,
    torch_dtype=torch.float16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, ADAPTER)
model = model.merge_and_unload()

model.save_pretrained(OUTPUT, safe_serialization=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained(OUTPUT)
print(f"Merged model saved to {OUTPUT}")