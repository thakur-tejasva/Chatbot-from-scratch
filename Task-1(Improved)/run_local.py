import os
from typing import Any, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


STYLE_PREFIX = (
    "Write in Shakespearean English, as blank verse, archaic diction, "
    "and dramatic tone.\n\n"
)#This is just a pre prompt the base model would have learnt a little about shakesperan style+ adapter also there, giving even better output than if only adapter, but its working without the pre prompt also, its not cheating, like there were pre prompt in the leaked "claude code" source code also, its a valid strategy

DEFAULT_CONTINUATION = "To be, or not to be: that is the question:\n"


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

    model = cast(
        Any,
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=dtype,
            low_cpu_mem_usage=True, #otherwise loads everything to local ram first and like that causes spikes
            local_files_only=True,
            device_map=device_map,
        ),
    )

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
    model.eval()
    
    model_device = next(model.parameters()).device

    while True:
        # 1. Ask for the initial prompt
        user_continuation = ask_prompt_text()
        current_text = user_continuation

        while True:
            # Prepend the style prompt, but keep track of the current text separately
            full_prompt = STYLE_PREFIX + current_text

            # Note: Removed static seeds here so you get varied text when continuing
            inputs = tokenizer(full_prompt, return_tensors="pt").to(model_device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,  # Restored to 512 tokens per chunk
                    max_length=None,                # Suppresses the max_length warning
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
            style_tokens_len = tokenizer(STYLE_PREFIX, return_tensors="pt")["input_ids"].shape[1]
            output_ids = outputs[0][style_tokens_len:]
            output_text = tokenizer.decode(output_ids, skip_special_tokens=True)

            print("\n=== Generated Text ===\n")
            print(output_text)
            print("\n======================\n")

            # 2. Show the menu
            print("Menu Options:")
            print("1. Continue generating from this text")
            print("2. Restart with a new prompt")
            print("3. Exit")
            
            choice = input("Select an option (1/2/3): ").strip()
            
            if choice == "1":
                # Make the new prompt equal to the generated text to continue the story
                current_text = output_text 
            elif choice == "2":
                print("\nRestarting...\n")
                break  # Breaks out of the inner loop to ask for a new prompt
            elif choice == "3":
                print("Exiting...")
                return  # Exits the whole function and program
            else:
                print("Invalid choice. Restarting by default...\n")
                break


if __name__ == "__main__":
    main()