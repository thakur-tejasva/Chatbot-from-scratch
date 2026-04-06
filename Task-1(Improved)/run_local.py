import os
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


STYLE_PREFIX = (
    "Write in Shakespearean English, as blank verse, archaic diction, "
    "and dramatic tone.\n\n"
)

DEFAULT_CONTINUATION = "To be, or not to be: that is the question:\n"


def _prepare_load_dir(model_dir: str):
    """
    If a folder contains both full model weights and adapter files, create a temp
    folder that excludes adapter files so Transformers won't auto-inject PEFT.
    Returns: (load_dir, temp_dir_obj_or_none)
    """
    src = Path(model_dir)
    has_full_weights = (src / "model.safetensors").exists() or (src / "pytorch_model.bin").exists()
    has_adapter_files = (src / "adapter_config.json").exists() or (src / "adapter_model.safetensors").exists()

    if not (has_full_weights and has_adapter_files):
        return str(src), None

    tmp = tempfile.TemporaryDirectory()
    dst = Path(tmp.name)

    for item in src.iterdir():
        if item.name.startswith("adapter_"):
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)

    return str(dst), tmp


def load_model_and_tokenizer(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if torch.cuda.is_available():
        dtype = torch.float16
        device_map = "auto"
    else:
        dtype = torch.float32
        device_map = None

    load_dir, tmp_dir_handle = _prepare_load_dir(model_dir)

    model = AutoModelForCausalLM.from_pretrained(
        load_dir,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
        device_map=device_map,
    )

    model._tmp_dir_handle = tmp_dir_handle
    return model, tokenizer


def ask_prompt_text() -> str:
    """
    Ask whether to use default continuation prompt or custom text.
    Returns the continuation part only (STYLE_PREFIX is always prepended later).
    """
    while True:
        choice = input("Use default continuation prompt? [Y]/n: ").strip().lower()
        if choice in ("", "y", "yes"):
            return DEFAULT_CONTINUATION
        if choice in ("n", "no"):
            custom = input("Enter custom continuation prompt: ").strip()
            if custom:
                if not custom.endswith("\n"):
                    custom += "\n"
                return custom
            print("Custom prompt cannot be empty. Try again.")
            continue
        print("Please enter Y or n.")


def main():
    # Use merged folder by default (cleanest for local inference).
    model_dir = os.path.join("model", "Task-1-Model-Merged")
    max_new_tokens = 512

    print(f"Loading model from: {model_dir}")
    model, tokenizer = load_model_and_tokenizer(model_dir)

    user_continuation = ask_prompt_text()
    full_prompt = STYLE_PREFIX + user_continuation

    model.eval()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    model_device = next(model.parameters()).device
    inputs = tokenizer(full_prompt, return_tensors="pt").to(model_device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_p=0.9,
            top_k=40,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
            renormalize_logits=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Hide only STYLE_PREFIX tokens; keep user_continuation + generated.
    style_tokens = tokenizer(STYLE_PREFIX, return_tensors="pt")["input_ids"].shape[1]
    output_ids = outputs[0][style_tokens:]
    output_text = tokenizer.decode(output_ids, skip_special_tokens=True)

    print("\n=== Generated Text ===\n")
    print(output_text)


if __name__ == "__main__":
    main()