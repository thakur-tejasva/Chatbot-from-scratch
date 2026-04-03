import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("ML/shakespeare_model")
model = AutoModelForCausalLM.from_pretrained("ML/hakespeare_model").to(device)

model.eval()

# Fix for tokenizers that do not define a pad token (common with causal LMs)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
if model.config.pad_token_id is None:
    model.config.pad_token_id = tokenizer.pad_token_id

if input("Do you want a custom initial prompt? (y/[n]) ").strip().lower() == "y":
    prompt = input("Enter your prompt: ")
else:
    prompt = "Life's but a walking shadow, a poor player / That struts and frets his hour upon the stage / And then is heard no more."

enc = tokenizer(
    prompt,
    return_tensors="pt",
    padding=True,
    truncation=True
)

input_ids = enc["input_ids"].to(device)
attention_mask = enc["attention_mask"].to(device)

output = model.generate(
    input_ids=input_ids,
    attention_mask=attention_mask,
    max_new_tokens=120,
    do_sample=True,
    top_k=50,
    temperature=0.8,
    pad_token_id=tokenizer.pad_token_id
)

print(tokenizer.decode(output[0], skip_special_tokens=True))