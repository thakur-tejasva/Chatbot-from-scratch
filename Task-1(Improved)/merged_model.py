import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main():
    base_model_name = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
    adapter_dir = "model/Task-1-Model(Improved)"
    save_dir = "model/Task-1-Model-Merged"

    print("1. Loading base tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    print("2. Downloading and loading the base model...")
    # Changed device_map to "auto" to use your GTX 1650
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto" 
    )

    print(f"3. Applying your trained adapter from {adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)

    print("4. Merging the adapter and base model permanently...")
    merged_model = peft_model.merge_and_unload()

    print(f"5. Saving the clean merged model to: {save_dir}...")
    merged_model.save_pretrained(save_dir, safe_serialization=True)
    tokenizer.save_pretrained(save_dir)

    print("\nSUCCESS! Your completely merged, local model is saved in:", save_dir)

if __name__ == "__main__":
    main()