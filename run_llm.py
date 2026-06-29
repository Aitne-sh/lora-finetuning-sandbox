import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import re

def main():
    # 1. モデルとトークナイザーのロード
    model_name = "google/gemma-3-1b-it"
    # model_name = "Qwen/Qwen3-0.6B"

    # 2. デバイスの選択 (MacBook Pro向け)
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
        print("Using device: MPS (Apple Silicon GPU)")
        # MPSでfloat16は数値的に不安定になることがあるため、float32を使用
        model_dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        print("Using device: CPU")
        model_dtype = torch.bfloat16  # CPUでも安定性のためfloat32を使用

    print(f"Selected model dtype: {model_dtype}")

    # トークナイザーのロード
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print(f"✅ Tokenizer loaded successfully: {model_name}")
    except Exception as e:
        print(f"❌ Error loading tokenizer: {e}")
        return

    # pad_tokenが設定されていない場合の処理
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"🔧 Set pad_token to eos_token: {tokenizer.eos_token}")

    # モデルのロード
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=model_dtype if model_dtype != "auto" else None,
            trust_remote_code=True,
        )
        model.to(device)
        model.eval()
        print(f"✅ Model loaded successfully: {model_name}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # システムプロンプトと会話履歴の初期化
    system_prompt = "あなたは有能なアシスタントです。質問に対して丁寧に回答してください。"
    conversation_history = [{"role": "system", "content": system_prompt}]

    # EOS token IDsの設定
    eos_token_ids_for_generation = []
    if tokenizer.eos_token_id is not None:
        eos_token_ids_for_generation.append(tokenizer.eos_token_id)
        print(f"📍 Using EOS token ID: {tokenizer.eos_token_id} (token: '{tokenizer.eos_token}')")

    # gemmaモデル特有のEOSトークンも追加
    observed_eos_tokens = ["<end_of_turn>", "<|im_end|>", "</s>"]
    for eos_str in observed_eos_tokens:
        eos_id = tokenizer.convert_tokens_to_ids(eos_str)
        if eos_id is not None and eos_id != tokenizer.unk_token_id:
            if eos_id not in eos_token_ids_for_generation:
                eos_token_ids_for_generation.append(eos_id)
                print(f"✅ Added special EOS token ID: {eos_id} (token: '{eos_str}')")
        else:
            print(f"ℹ️  Special EOS token '{eos_str}' not found or is UNK token")

    if not eos_token_ids_for_generation:
        print("⚠️  No valid EOS token IDs found! Generation may not terminate correctly.")
    else:
        print(f"🎯 Final EOS token IDs for generation: {eos_token_ids_for_generation}")

    print(f"\n🤖 AI Chat Session Started (type 'exit' or 'quit' to end)")
    print("=" * 60)

    # メインループ
    while True:
        try:
            user_input = input("\n💬 You: ")
        except EOFError:
            print("\n👋 Exiting...")
            break

        # 終了コマンドのチェック
        if user_input.lower() in ["exit", "quit", "終了", "やめる"]:
            print("👋 Chat session ended. See you later!")
            break

        # 空の入力をスキップ
        if not user_input.strip():
            continue

        # 特別なコマンド処理
        if user_input.lower() == "history":
            print("\n📚 Conversation History:")
            for i, msg in enumerate(conversation_history[1:], 1):  # systemプロンプトは除外
                role_emoji = "💬" if msg["role"] == "user" else "🤖"
                print(f"{i}. {role_emoji} {msg['role'].capitalize()}: {msg['content'][:100]}...")
            continue

        if user_input.lower() == "clear":
            conversation_history = [{"role": "system", "content": system_prompt}]
            print("🧹 Conversation history cleared!")
            continue

        # ユーザー入力を会話履歴に追加
        conversation_history.append({"role": "user", "content": user_input})

        # チャットテンプレートの適用
        try:
            prompt = tokenizer.apply_chat_template(
                conversation_history,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception as e:
            print(f"❌ Error applying chat template: {e}")
            conversation_history.pop()  # エラーが発生した場合、追加した入力を削除
            continue

        # トークン化
        inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True).to(device)

        # pad_token_idの設定
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        print("Assistant: (Generating...)", end="", flush=True)
        
        # テキスト生成
        with torch.no_grad():
            output_sequences = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=2048,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.8,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_ids_for_generation if eos_token_ids_for_generation else None
            )

        # 生成されたテキストのデコード
        num_input_tokens = inputs["input_ids"].shape[1]
        generated_ids = output_sequences[0][num_input_tokens:]
        raw_response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # レスポンスのクリーンアップ
        assistant_response = raw_response
        
        # 複数のEOSトークンでの分割処理
        eos_tokens_to_check = ["<end_of_turn>", "<|im_end|>", "</s>"]
        if tokenizer.eos_token:
            eos_tokens_to_check.append(tokenizer.eos_token)
        
        for eos_token in eos_tokens_to_check:
            if eos_token and eos_token in raw_response:
                assistant_response = raw_response.split(eos_token)[0].strip()
                print(f"🔍 Split response using EOS token: '{eos_token}'")
                break

        # Markdown形式の太字をANSIエスケープコードに変換
        formatted_response = re.sub(r"\*\*(.*?)\*\*", r"\033[1m\1\033[0m", assistant_response)

        print(f"\r🤖 Assistant: {formatted_response}\n")
        
        # アシスタントの回答を会話履歴に追加
        conversation_history.append({"role": "assistant", "content": assistant_response})

if __name__ == "__main__":
    main()
