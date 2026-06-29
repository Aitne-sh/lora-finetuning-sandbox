import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import os
from dotenv import load_dotenv
import json

load_dotenv(override=True)

def validate_environment():
    """環境変数の検証"""
    model_name = os.getenv("BASE_MODEL_NAME")
    prefix = os.getenv("PREFIX")
    
    if not model_name:
        raise ValueError("BASE_MODEL_NAME environment variable is not set")
    if not prefix:
        raise ValueError("PREFIX environment variable is not set")
    
    return model_name, prefix

def validate_dataset(dataset_file):
    """データセットファイルの事前検証"""
    if not os.path.exists(dataset_file):
        raise FileNotFoundError(f"Dataset file {dataset_file} not found")
    
    line_count = 0
    error_count = 0
    
    with open(dataset_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line_count += 1
            try:
                data = json.loads(line.strip())
                if "messages" not in data:
                    print(f"Warning: Line {line_num} missing 'messages' field")
                    error_count += 1
                elif not isinstance(data["messages"], list):
                    print(f"Warning: Line {line_num} 'messages' is not a list")
                    error_count += 1
            except json.JSONDecodeError as e:
                print(f"Error: Line {line_num} has invalid JSON: {e}")
                error_count += 1
    
    print(f"Dataset validation: {line_count} lines total, {error_count} errors found")
    if error_count > line_count * 0.1:  # 10%以上のエラー率
        raise ValueError(f"Too many errors in dataset: {error_count}/{line_count}")
    
    return line_count, error_count

def main():
    try:
        model_name, prefix = validate_environment()
    except ValueError as e:
        print(f"Environment error: {e}")
        return
    
    dataset_file = "fine_tune_data.jsonl"
    output_dir_base = f"./{prefix}"
    final_model_path = os.path.join(output_dir_base, "final_model")
    
    # デバイス設定の改善
    if torch.backends.mps.is_available():
        device_map = {"": "mps"}
        print("Using Apple MPS device")
    elif torch.cuda.is_available():
        device_map = {"": "cuda"}
        print("Using CUDA device")
    else:
        device_map = {"": "cpu"}
        print("Using CPU device")

    # データセット事前検証
    try:
        line_count, error_count = validate_dataset(dataset_file)
    except (FileNotFoundError, ValueError) as e:
        print(f"Dataset validation failed: {e}")
        return

    print(f"Loading base model: {model_name}")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True,
            attn_implementation='eager'  # Gemmaモデル推奨設定
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(f"Loading tokenizer: {model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return

    # トークナイザーの設定
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
        print(f"Set pad_token to eos_token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
    
    # トークン情報の確認
    print(f"EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
    print(f"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
    print(f"Model config - EOS ID: {model.config.eos_token_id}, PAD ID: {model.config.pad_token_id}")

    print("Configuring LoRA for tone/style fine-tuning...")
    # LoRA設定の改善
    lora_config = LoraConfig(
        r=16,  # ランクを16に増加（口調学習には表現力が重要）
        lora_alpha=32,  # rの2倍に設定
        target_modules=[
            # Attention層（必須）
            "q_proj", "v_proj", "k_proj", "o_proj",
            # FFN層（口調学習に重要）
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.05,  # ドロップアウト率を少し下げる
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    try:
        model = get_peft_model(model, lora_config)
        print("Trainable parameters after LoRA configuration:")
        model.print_trainable_parameters()
        
        # MPS環境での勾配計算問題対策
        model.train()  # 明示的にトレーニングモードに設定
        
        # LoRAパラメータの勾配設定を確認・修正
        for name, param in model.named_parameters():
            if param.requires_grad:
                # 勾配が必要なパラメータのデバイス確認
                if param.device.type != 'mps' and torch.backends.mps.is_available():
                    print(f"Warning: Parameter {name} not on MPS device")
        
        print("Model prepared for training")
    except Exception as e:
        print(f"Error applying LoRA: {e}")
        return

    print(f"Loading dataset from: {dataset_file}")
    try:
        raw_dataset = load_dataset("json", data_files=dataset_file, split="train")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    def format_and_tokenize(example):
        """データフォーマット関数の改善"""
        try:
            if "messages" not in example:
                raise KeyError("Missing 'messages' field")
            
            messages = example["messages"]
            if not isinstance(messages, list):
                raise TypeError("'messages' field must be a list")
            
            # apply_chat_templateを使用
            text = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=False
            )
            
            # EOSトークンの確認と追加
            if not text.endswith(tokenizer.eos_token):
                text += tokenizer.eos_token
            
            # トークン化
            tokenized = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=512,
                return_tensors="pt"
            )
            
            # ラベル設定
            tokenized["labels"] = tokenized["input_ids"].clone()
            
            # テンソルの次元を調整
            return {k: v[0] for k, v in tokenized.items()}
            
        except Exception as e:
            print(f"Formatting error for example: {e}")
            print(f"Example content: {example}")
            # エラーの場合は None を返して後で除外
            return None

    print("Tokenizing dataset...")
    # データセットの処理を改善
    tokenized_dataset = raw_dataset.map(format_and_tokenize, remove_columns=raw_dataset.column_names)
    # None（エラー）のエントリを除外
    tokenized_dataset = tokenized_dataset.filter(lambda x: x is not None)
    
    if len(tokenized_dataset) == 0:
        print("Error: No valid examples after tokenization")
        return
    
    print(f"Successfully tokenized {len(tokenized_dataset)} examples")

    # 学習設定の改善
    training_args = TrainingArguments(
        output_dir=output_dir_base,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        num_train_epochs=3,  # エポック数を3に増加
        logging_steps=5,
        save_steps=50,
        save_total_limit=3,  # 保存数を増加
        # データ型設定 - 初期化時はFalseにしてバグ回避
        fp16=False,
        bf16=False,  # 初期化時はFalseに設定
        gradient_checkpointing=False,  # MPS環境では無効化
        report_to="none",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_first_step=True,
        eval_strategy="no",  # 評価は行わない
        dataloader_drop_last=True,  # バッチサイズを統一
    )

    # Apple MPS/CUDA環境でのbf16設定（初期化後に設定してバグ回避）
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        training_args.bf16 = True
        print("bf16 enabled for MPS/CUDA device")
    else:
        print("Using fp32 for CPU device")

    # Trainerの設定
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("Starting training...")
    try:
        trainer.train()
        print("Training finished successfully.")
    except Exception as e:
        print(f"Error during training: {e}")
        return

    # モデル保存
    print(f"Saving final LoRA adapter to: {final_model_path}")
    try:
        os.makedirs(final_model_path, exist_ok=True)
        trainer.save_model(final_model_path)
        tokenizer.save_pretrained(final_model_path)
        print("Model saved successfully.")
    except Exception as e:
        print(f"Error saving model: {e}")
        return

    print("Fine-tuning script completed successfully!")
    print(f"To load the fine-tuned model (LoRA weights):")
    print(f"  from peft import PeftModel")
    print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
    print(f"  base_model_name = '{model_name}'")
    print(f"  adapter_path = '{final_model_path}'")
    print(f"  model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)")
    print(f"  model = PeftModel.from_pretrained(model, adapter_path)")
    print(f"  tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)")

if __name__ == "__main__":
    main() 