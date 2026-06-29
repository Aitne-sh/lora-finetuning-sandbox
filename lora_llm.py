import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import os
from dotenv import load_dotenv

load_dotenv(override=True)

def main():
    model_name = os.getenv("BASE_MODEL_NAME")
    prefix = os.getenv("PREFIX")
    dataset_file = "fine_tune_data.jsonl"  # 口調を学習させるためのデータセット
    output_dir_base = f"./{prefix}" # 出力ディレクトリ名を変更
    final_model_path = os.path.join(output_dir_base, "final_model")
    device_map = {"": "mps"} # Apple Silicon (MPS) を使用

    print(f"Loading base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16, # bfloat16を使用 (対応ハードウェアの場合)
        device_map=device_map,
        trust_remote_code=True
    )

    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
        print(f"Set pad_token to eos_token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
    
    # EOSトークンとパッドトークンの整合性を確認
    print(f"EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")
    print(f"PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
    print(f"Model config - EOS ID: {model.config.eos_token_id}, PAD ID: {model.config.pad_token_id}")

    print("Configuring LoRA for tone/style fine-tuning...")
    lora_config = LoraConfig(
        r=8,  # LoRAランク: 口調固定のため、ある程度の表現力を持たせる。8から16へ増加。
        lora_alpha=16,  # LoRAアルファ: 一般的にrの2倍。rの変更に伴い調整。
        target_modules=[
            "q_proj", "v_proj", "k_proj", "o_proj",
            # "k_proj", "o_proj", # Attention層の射影はスタイルに影響大
            # "gate_proj", "up_proj", "down_proj"    # FFN層もターゲットに追加して表現力を向上
        ],
        lora_dropout=0.08,  # LoRA層のドロップアウト率。過学習防止。
        bias="none",  # バイアス項の学習は行わない
        task_type="CAUSAL_LM", # タスクタイプを指定
    )
    model = get_peft_model(model, lora_config)
    print("Trainable parameters after LoRA configuration:")
    model.print_trainable_parameters()

    print(f"Loading dataset from: {dataset_file}")
    try:
        # データセットは "messages" というキーを持ち、その値がチャット形式のリストであることを想定
        raw_dataset = load_dataset("json", data_files=dataset_file, split="train")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    def format_and_tokenize(example):
        try:
            # apply_chat_templateを使用して、モデルが期待するチャット形式のプロンプトを生成
            # add_generation_prompt=Falseにして、EOSトークンが適切に含まれるようにする
            text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
            
            # EOSトークンが明示的に含まれていない場合は追加
            if not text.endswith(tokenizer.eos_token):
                text += tokenizer.eos_token
            
            tokenized = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=512,       # トークン長の最大値。モデルやVRAMに応じて調整。
                return_tensors="pt"
            )
            # Causal LMの学習では、ラベルは入力IDと同じにする
            tokenized["labels"] = tokenized["input_ids"].clone()
            return {k: v[0] for k, v in tokenized.items()} # バッチ処理のため[0]で最初の要素を取得
        except Exception as e:
            print(f"Formatting error for example {example}: {e}")
            # エラーが発生した場合は空の辞書を返してスキップさせるか、エラー処理を行う
            return {}

    print("Tokenizing dataset...")
    # filterを使って、フォーマットエラーが発生したデータを排除する
    tokenized_dataset = raw_dataset.map(format_and_tokenize).filter(lambda x: len(x) > 0)


    training_args = TrainingArguments(
        output_dir=output_dir_base,
        per_device_train_batch_size=2, # 1デバイスあたりのバッチサイズ。VRAMに応じて調整。
        gradient_accumulation_steps=8, # 実質的なバッチサイズを増やす (2 * 8 = 16)
        learning_rate=5e-5, # 学習率: 口調固定のため、やや低めに設定 (例: 5e-5 ~ 2e-4)。最小は1e-5。
        num_train_epochs=2, # 学習エポック数: 口調学習のため、1エポックよりは学習させたい。データ量に応じて調整。元の1から変更。
        logging_steps=5,   # ログ出力の頻度
        save_steps=50,      # モデル保存の頻度 (ディスク容量と相談)
        fp16=False,
        bf16=False,         # ← 一旦Falseに
        gradient_checkpointing=False,
        report_to="none",   # wandbなどのレポートツールを使わない場合は"none"
        warmup_ratio=0.03,  # 学習率のウォームアップの割合。学習初期の安定化(default: 0.03)。
        lr_scheduler_type="cosine", # 学習率スケジューラの種類 (例: "linear", "cosine")
        save_total_limit=2, # 保存するチェックポイントの最大数
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    # 直近のupdateで仕様変更がありおそらくCUDAしか参照していない
    # そのためbf16が有効な"MAC"を使用する場合は、トレーニング開始前にbf16を有効にする
    trainer.args.bf16 = True

    print("Starting training...")
    try:
        trainer.train()
        print("Training finished.")
    except Exception as e_train:
        print(f"Error during training: {e_train}")
        return

    print(f"Saving final LoRA adapter to: {final_model_path}")
    os.makedirs(final_model_path, exist_ok=True)
    trainer.save_model(final_model_path) # LoRAアダプタのみ保存
    tokenizer.save_pretrained(final_model_path) # トークナイザーも保存
    print("Fine-tuning script completed.")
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