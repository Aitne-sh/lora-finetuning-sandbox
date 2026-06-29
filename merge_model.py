import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import hf_hub_download

def is_local_model(path):
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json"))

def main():
    parser = argparse.ArgumentParser(description="Merge a base model and a LoRA adapter.")
    parser.add_argument("--model", required=True, help="Base model name or local path (e.g. 'gemma-3-1b-it' or './base_model')")
    parser.add_argument("--lora", required=True, help="Path to LoRA adapter")
    parser.add_argument("--output", default="merged_model", help="Path to save merged model")
    parser.add_argument("--type", default="auto", help="Torch dtype for loading the model (e.g., 'float16', 'bfloat16', 'auto')") # Added dtype option
    
    args = parser.parse_args()

    # Auto-detect model source
    model_source = args.model if is_local_model(args.model) else args.model
    model_type = "local" if is_local_model(args.model) else "hub"
    print(f"🔹 Loading base model ({model_type}): {model_source}")

    base_model = AutoModelForCausalLM.from_pretrained(
        model_source,
        torch_dtype=getattr(torch, args.type) if args.type != "auto" else "auto",
        device_map="auto",
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)

    print(f"🔹 Loading LoRA adapter from: {args.lora}")
    model = PeftModel.from_pretrained(base_model, args.lora)

    print("🔄 Merging LoRA weights into base model...")
    model = model.merge_and_unload()

    print(f"💾 Saving merged model to: {args.output}")
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)

    print("✅ Merge complete. Merged model is saved to:", args.output)

if __name__ == "__main__":
    main()
