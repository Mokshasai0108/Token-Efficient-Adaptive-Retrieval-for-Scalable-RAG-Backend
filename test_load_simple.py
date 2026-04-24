import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os

model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
hf_token = os.getenv("HF_TOKEN")

print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"PyTorch Version: {torch.__version__}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, # Use float16
    bnb_4bit_use_double_quant=False,      # Simplify
)

print("Starting model load with device_map='auto'...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto", # Let accelerate handle it
        token=hf_token,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    print("Model loaded successfully!")
    print(f"Final device map: {model.hf_device_map}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
