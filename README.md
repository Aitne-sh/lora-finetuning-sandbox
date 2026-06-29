# lora-finetuning-sandbox — LoRA ファインチューニング学習プロジェクト

> ⚠️ **これは学習・実験用の個人プロジェクトです。**
> LoRA（Low-Rank Adaptation）による LLM ファインチューニングの一連の流れを、
> 実際に手を動かして理解するために作成したものです。製品コードではありません。
>
> 📅 **作成時期: 2025年5月**（主要スクリプト・データセットは 2025-05-03〜05-25 に作成。
> 本 README は当時のものを 2026-06 にアーカイブ用として最新化）。

---

## 📖 概要

LoRA を使って Google の **Gemma 3（1B / 4B）** に「東京の今どきギャル」キャラの口調を
学習させ、**学習 → マージ → GGUF 変換 → ローカル推論** までの一連のワークフローを
ひと通り試したプロジェクトです。**Apple Silicon（MPS）** での実行を主眼にしています。

このプロジェクトで触れている要素（＝学習テーマ）:

- 🧩 **PEFT / LoRA** による軽量ファインチューニング
- 💬 `apply_chat_template` と **EOS トークン**の扱い（Gemma の `<end_of_turn>` 等）
- 🔗 LoRA アダプタとベースモデルの **マージ**（`merge_and_unload`）
- 📦 **llama.cpp** を使った **GGUF 変換**、**Ollama** での実行（Modelfile）
- 🖥️ MPS / CUDA / CPU の自動判定と bf16 まわりのハマりどころ

---

## 📁 プロジェクト構成

```
lora-finetuning-sandbox/
├── lora_llm.py              # LoRA ファインチューニング（基本版: r=8）
├── lora_llm_improved.py     # 改良版（推奨。検証付き / r=16 / FFN層も対象）
├── merge_model.py           # LoRA アダプタ + ベースモデルのマージ（CLI）
├── run_llm.py               # ベースモデルとの対話チャット
├── run_tuned_llm.py         # LoRA 適用済みモデルとの対話チャット
├── jsonl_checker.py         # データセットの JSON 妥当性チェック
├── fine_tune_data.jsonl     # ファインチューニング用データセット（240 件）
├── .env.example             # 環境変数のテンプレート（.env はコミット対象外）
├── requirements.txt         # 依存パッケージ
├── gemma-3-1b-it/           # 1B 用 LoRA アダプタの出力先（重みは Git 管理外）
│   └── final_model/         #   └ adapter_config.json などの設定のみコミット
├── gemma-3-4b-it/           # 4B 用 LoRA アダプタの出力先（重みは Git 管理外）
├── gguf/                    # GGUF 変換物の保存先（model_card.txt = Ollama Modelfile）
└── （llama.cpp/）           # GGUF 変換ツール ※別途 clone。Git 管理対象外
```

> **Git 管理について:** モデルの重み（`*.safetensors` / `*.pt` / `*.gguf` / `tokenizer.json`）、
> チェックポイント、`llama.cpp/`（サードパーティ）は容量が大きいため `.gitignore` で除外しています。
> LoRA のハイパーパラメータが分かる `adapter_config.json` など小さな設定ファイルは残しています。

---

## 🛠 セットアップ

```bash
# 1) 依存パッケージ
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) 環境変数（.env.example をコピーして編集）
cp .env.example .env

# 3) GGUF 変換を使う場合は llama.cpp を clone
git clone https://github.com/ggerganov/llama.cpp
```

`.env` の内容（このプロジェクトで実際に使った値）:

```bash
BASE_MODEL_NAME="google/gemma-3-1b-it"   # ベースモデル（HF のモデル名 or ローカルパス）
PREFIX="gemma-3-1b-it"                    # 出力ディレクトリ名 = ./<PREFIX>/final_model
MAX_LENGTH=512                            # トークン長の最大値
```

> Gemma はゲート付きモデルです。事前に [Hugging Face](https://huggingface.co/google/gemma-3-1b-it)
> で利用規約に同意し、`huggingface-cli login` でログインしておいてください。

---

## 🚀 使い方

### 1. LoRA ファインチューニング

データセット `fine_tune_data.jsonl` はチャット形式（1 行 1 JSON）:

```json
{"messages": [
  {"role": "system", "content": "システムプロンプト"},
  {"role": "user", "content": "ユーザーの質問"},
  {"role": "assistant", "content": "アシスタントの回答"}
]}
```

```bash
# 基本版（r=8, Attention 層のみ, 2 epoch）
python lora_llm.py

# 改良版（推奨。環境変数/データセット検証あり, r=16, FFN 層も対象, 3 epoch）
python lora_llm_improved.py
```

**実際に保存済みのアダプタ（`*/final_model/adapter_config.json`）は改良版の設定で学習:**

| 項目 | 値 |
|---|---|
| `r`（ランク） | 16 |
| `lora_alpha` | 32 |
| `target_modules` | `q/k/v/o_proj` + `gate/up/down_proj`（全 7 モジュール） |
| `lora_dropout` | 0.05 |
| バッチ | `per_device=2 × grad_accum=8` ＝実質 16 |
| 学習率 / スケジューラ | `5e-5` / cosine（warmup 0.03） |
| エポック | 3 / `max_length=512` |

### 2. モデルマージ

```bash
python merge_model.py \
  --model google/gemma-3-1b-it \
  --lora ./gemma-3-1b-it/final_model \
  --output ./merged_model \
  --type auto            # auto | float16 | bfloat16
```

### 3. GGUF 形式への変換（llama.cpp）

```bash
cd llama.cpp

# マージ済み HF モデル → GGUF
python convert_hf_to_gguf.py ../merged_model --outdir ../gguf --outtype f16
#   outtype 例: f32 / f16 / q8_0 / q5_1 / q4_0 ...

# LoRA アダプタを直接 GGUF 化する場合
python convert_lora_to_gguf.py ../gemma-3-1b-it/final_model --base google/gemma-3-1b-it
```

変換後は `gguf/model_card.txt`（Ollama 用 Modelfile）を参考に Ollama へ登録できます:

```bash
ollama create gal-gemma -f gguf/model_card.txt
ollama run gal-gemma
```

### 4. モデルとの対話

```bash
python run_llm.py         # ベースモデル（gemma-3-1b-it をハードコード）
python run_tuned_llm.py   # LoRA 適用済み（ギャルキャラの system prompt 内蔵）
```

対話中のコマンド: `history`（履歴表示） / `clear`（履歴クリア） / `exit`・`quit`（終了）。

---

## 📊 量子化レベルの目安

| 量子化レベル | ファイルサイズ | 品質 | 用途 |
|-------------|---------------|------|------|
| f32         | 最大          | 最高 | 研究・開発用 |
| f16         | 大            | 高   | 高品質推論 |
| q8_0        | 中            | 良   | バランス型 |
| q5_1        | 中小          | 良   | 実用的 |
| q4_0        | 小            | 可   | 軽量化重視 |

---

## 💡 学習メモ / ハマりどころ

- **MPS と bf16:** `TrainingArguments` 初期化時は `bf16=False` にし、生成後に
  `trainer.args.bf16 = True` を後付けで設定（CUDA 前提の仕様変更を回避するため）。
  `lora_llm.py` / `lora_llm_improved.py` 双方でこの対応を入れている。
- **EOS トークン:** Gemma は `<end_of_turn>` で応答が止まる。推論側では複数の EOS 候補
  （`<end_of_turn>` / `</s>` 等）を `eos_token_id` に渡し、出力も EOS で split している。
- **データ品質:** 口調を固定する用途なので、一貫したトーン・スタイルのデータを揃えるのが肝。
- **エポック数:** 過学習を避けるため 1〜3 epoch 程度。
- **メモリ不足時:** バッチサイズを 1 に / `gradient_checkpointing=True` / より小さいモデル。

---

## 📝 注意事項

- ファインチューニング・GGUF 変換ともに相応のメモリ / ディスク容量を要します。
- Apple Silicon では Metal Performance Shaders（MPS）が有効であることを確認してください。
- 各モデルのライセンス（Gemma の利用規約等）を確認のうえ利用してください。

## 🔗 参考資料

- [LoRA 論文](https://arxiv.org/abs/2106.09685)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)
- [Transformers Documentation](https://huggingface.co/docs/transformers)
