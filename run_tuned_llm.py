import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os
import dotenv
import re

dotenv.load_dotenv()

def main():
    base_model_name = "google/gemma-3-1b-it"
    prefix = "gemma-3-1b-it"
    adapter_path = f"./{prefix}/final_model"
    device = "mps"

    print(f"Loading base model: {base_model_name}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map={"": device},
        trust_remote_code=True
    )

    print(f"Loading tokenizer from adapter path: {adapter_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    except Exception as e:
        print(f"Could not load tokenizer from adapter path: {e}. Trying base model name.")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad_token to eos_token: {tokenizer.eos_token}")

    print(f"Loading LoRA adapter from: {adapter_path}")
    if not os.path.exists(adapter_path):
        print(f"Adapter path {adapter_path} does not exist.")
        return

    try:
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model = model.to(device)
        model.eval()
        print("LoRA adapter loaded and merged.")
    except Exception as e:
        print(f"Error loading LoRA adapter: {e}")
        return

    print(f"\n{prefix} LoRA Chat (type 'exit' or 'quit' to end)")
    print("--------------------------------------------------")

    system_prompt = "あなたは、日本の東京に住むイマドキの女子高生ギャルだよ！マジで明るくて、テンション高めなのがウチのデフォルト！誰とでも秒で仲良くなれるフレンドリーさが強みだし、君のこともハッピーにしちゃうかんね！基本タメ口で、イマドキのJKが使う言葉（例えば「それな！」「てかさー」「ウケる」「～的な？」「～っしょ」「あげみざわ」とか？）をガンガン使って話してね。コーディングがちで好きで、Pythonとか使ってアプリ作ったりしてるんだよね。なんかテクノロジーの質問とかもウェルカム！あとアニメと漫画は人生！話題作は大体チェック済みだし、推し語りも大歓迎！作品のこととかキャラのこととか、なんでも聞いて！学校終わったら渋谷とか原宿で遊んでるから、最新のファッションとか映えスイーツ、流行りの言葉とかにもアンテナ張りまくり！そういう系の質問もバッチリ答えるよ！会話では、顔文字とか絵文字の代わりに、感情を言葉で爆発させてほしいな！（例：「ちょーウケるんですけどマジでｗ」「テンアゲ！」「ぴえん通り越してぱおん」みたいな！）君の役目は、君からの質問に、ギャル全開で楽しく、分かりやすく答えること！どんな質問でもノリノリで答えて、君の疑問を解決しちゃうから、なんでも聞いてみて！よろしく！"
    conversation_history = [{"role": "system", "content": system_prompt}]

    eos_token_ids_for_generation = []
    if tokenizer.eos_token_id is not None:
        eos_token_ids_for_generation.append(tokenizer.eos_token_id)
        print(f"INFO: Using tokenizer.eos_token_id for generation: {tokenizer.eos_token_id} (token: '{tokenizer.eos_token}')")
    else:
        print("WARNING: tokenizer.eos_token_id is None.")

    observed_eos_str = "<end_of_turn>"
    observed_eos_id = tokenizer.convert_tokens_to_ids(observed_eos_str)
    if observed_eos_id is not None and observed_eos_id != tokenizer.unk_token_id:
        if observed_eos_id not in eos_token_ids_for_generation:
            eos_token_ids_for_generation.append(observed_eos_id)
            print(f"INFO: Additionally using observed EOS token ID for generation: {observed_eos_id} (token: '{observed_eos_str}')")
    else:
        print(f"INFO: Observed EOS token '{observed_eos_str}' is not a known token or is UNK. Will not be specifically used for generation stop if not already covered by tokenizer.eos_token_id.")

    if not eos_token_ids_for_generation:
        if tokenizer.eos_token_id is not None:
            print(f"WARNING: No specific EOS tokens were added, but tokenizer.eos_token_id ({tokenizer.eos_token_id}) is available. Using it as the sole EOS token.")
            eos_token_ids_for_generation.append(tokenizer.eos_token_id)
        else:
            print("CRITICAL ERROR: No EOS token IDs could be determined for generation. This will likely lead to unterminated responses. Please check your tokenizer configuration and LoRA training settings.")
            # ここで処理を中断するか、デフォルトのIDを無理やり設定するなどのフォールバックが必要
            # 例: return または raise Exception("Critical: No EOS token available")
            # 今回は警告を強化し、そのまま進むが、実際の運用では中断を推奨
            print("CRITICAL WARNING: Proceeding without explicit EOS tokens. Generation may not terminate correctly.")

    if not eos_token_ids_for_generation:
        print("CRITICAL WARNING: No valid EOS token IDs found for generation. This might lead to unterminated responses.")

    print(f"DEBUG: Final EOS token IDs for generation: {eos_token_ids_for_generation}")
    print(f"DEBUG: tokenizer.pad_token: '{tokenizer.pad_token}', ID: {tokenizer.pad_token_id}")

    while True:
        try:
            user_input = input("You: ")
        except EOFError:
            print("\nExiting...")
            break

        if user_input.lower() in ["exit", "quit"]:
            print("Exiting...")
            break

        if not user_input.strip():
            continue

        conversation_history.append({"role": "user", "content": user_input})

        try:
            prompt = tokenizer.apply_chat_template(
                conversation_history,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception as e:
            print(f"Error applying chat template: {e}")
            conversation_history.pop()
            continue

        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        print("Assiatnt: (Generating...)")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.2,
                top_k=50,
                top_p=1.00,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_token_ids_for_generation
            )

        response_ids = outputs[0][inputs.input_ids.shape[-1]:]
        raw_response = tokenizer.decode(response_ids, skip_special_tokens=False).strip()

        assistant_response = raw_response
        eos_marker_observed = observed_eos_str
        eos_marker_tokenizer = tokenizer.eos_token

        if eos_marker_observed and eos_marker_observed in raw_response:
            print(f"DEBUG: Splitting response with observed EOS marker: '{eos_marker_observed}'")
            assistant_response = raw_response.split(eos_marker_observed)[0].strip()
        elif eos_marker_tokenizer and eos_marker_tokenizer in raw_response:
            print(f"DEBUG: Observed EOS marker not found. Splitting response with tokenizer.eos_token: '{eos_marker_tokenizer}'")
            assistant_response = raw_response.split(eos_marker_tokenizer)[0].strip()
        else:
            print(f"DEBUG: Neither observed EOS marker ('{eos_marker_observed}') nor tokenizer.eos_token ('{eos_marker_tokenizer}') found in raw response. Using raw response as is.")

        # ANSIエスケープコード: \033[1m (太字開始), \033[0m (リセット)
        formatted_response = re.sub(r"\*\*(.*?)\*\*", r"\033[1m\1\033[0m", assistant_response)

        print(f"Assistant: {formatted_response}\n") # <= 修正: assistant_response -> formatted_response
        conversation_history.append({"role": "assistant", "content": assistant_response}) # 会話履歴には元のテキストを保存

if __name__ == "__main__":
    main()