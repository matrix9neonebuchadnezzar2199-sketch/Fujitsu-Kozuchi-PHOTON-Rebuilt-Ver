# 03. 実測: Qwen2.5-0.5B-Instruct での読解と校正の切り分け

- 対象コミット: `3df2946`（α1.1.1）
- 作成日: 2026-12-07

## 結論

1. PR #4・#6 の結果を、別の環境（Windows x64、Q8_0）でも再現しました。プロンプトと回答が 1 チャンク（64 トークン）に収まる場合だけ正解し、圧縮が 1 回でも入ると全問不正解です。
2. **校正値の選び方は主因ではありません**。校正前の初期点（identity）のサイドカーでも、校正後とまったく同じ問題で失敗しました。
3. **prefix の潜在ベクトルは、圧縮した内容を運べておらず、生成を壊しています**。prefix をほぼゼロにすると、出力は「123」のような形の整った 3 桁に戻りました。内容は読めていませんが、記号の繰り返しや空出力は消えました。
4. ネイティブ校正は、検証 NLL を **5.436 から 5.642 へ悪化させた点**をそのまま書き出しました。

PR #4 が未解決として残した「変換時の校正と推論時の階層処理のどちらが精度差に寄与したか」に対しては、**階層処理（凍結モデルに潜在ベクトルを読ませる構造）が主因**というのが本測定の答えです。

## 環境

| 項目 | 値 |
|---|---|
| OS / CPU | Windows 11 Pro x64 / AMD Ryzen 7 9800X3D（CPU 推論のみ） |
| ツールチェーン | Visual Studio 2022 Build Tools（MSVC 14.44）、CMake 4.4.2、Python 3.12.12 |
| llama.cpp | `527b67126edabbaec810786ef4ffa98046f6e7b0`（README の指定どおり） |
| モデル | [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) `qwen2.5-0.5b-instruct-q8_0.gguf`、SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` |
| 変換設定 | 既定値（`chunk_size=64`、`prefix_tokens=4`、`prompt_tail_tokens=16`、`rank=16`）。PyTorch 未導入のためネイティブ校正 |
| 生成 | greedy、最大 8 トークン、完全一致で採点（`tests/reading_comparison.py`） |

## 比較したサイドカー

| 名前 | 作り方 | 傾き | prefix ゲイン | retrieval |
|---|---|---:|---:|---:|
| native | `shino-engine MODEL.gguf`（自動校正） | 1.05 | 1.00 | 0 |
| native + retrieval | `converter.py convert … --retrieval-tokens 32` | 1.05 | 1.00 | 32 |
| identity | `scripts/ablate_sidecar.py`（校正の初期点） | 0 | 1.00 | 0 |
| zero_prefix | `scripts/ablate_sidecar.py` | 0 | 1e-6 | 0 |

## 結果: 既定の読解スイート（9 問）

| 補足行 | 入力トークン | 圧縮チャンク数 | llama.cpp | native | native + retrieval | identity | zero_prefix |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 38 | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 3 | 86 | 2 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 42 | 742 | 12 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 合計 | | | **9/9** | 3/9 | 3/9 | 3/9 | 3/9 |

不正解時の出力の例（正解は `517` / `284` / `936`）:

| サイドカー | 出力 |
|---|---|
| native | `ùùùùùùùù`、`\|\|\|\|\|\|\|\|`、`---\n\n---\n\n…`、`答案:答案\n\n…` |
| native + retrieval | `Record 2: the assistant to record`、`The code for the Green locker is ` |
| identity | `\|\|\|\|\|\|\|\|`、空出力、`The answer is the answer to the question` |
| zero_prefix | 6 問すべて `123` |

## 結果: 64 トークン境界スイート（12 問）

| 入力トークン | 圧縮チャンク数 | llama.cpp | native | native + retrieval | identity | zero_prefix |
|---:|---:|---:|---:|---:|---:|---:|
| 55 | 0 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| 63 | 0 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 64 | 1 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| 65 | 1 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |

63 トークンの入力では、回答の 1 文字目を出した時点で初回のチャンク遷移が起きます。このときの出力は次のとおりで、どのサイドカーでも**先頭の 1 桁は正しく**、遷移の直後から崩れます。

| サイドカー | 517 | 284 | 936 |
|---|---|---|---|
| native | `5 digits.` | `20000000` | `933\n933\n` |
| identity | `5 digits.` | `20000000` | `9.      ` |
| zero_prefix | `523` | `222` | `987` |

## 校正の監査値（native）

`.photon` のマニフェストに記録された値です。

| 項目 | 値 |
|---|---|
| `validation_nll_initial`（初期点 `(0, 1)`） | 5.436 |
| `validation_nll_final`（採用した点 `(1.05, 1.00)`） | **5.642** |
| 訓練例 / 検証例 | 8 / 4（合成テンプレート 1 種類） |

採用した点は初期点より検証 NLL が悪いのに、そのまま書き出されています。原因は [04](04-findings-and-proposals.md) の F2 を参照してください。なお、3 桁の数字を答えるだけのタスクで NLL が 5 を超えている時点で、どちらの点でも階層経路はタスクを解けていません。

## 解釈

- identity と native が同じ問題で失敗し、prefix を消すと出力の形だけが戻ることから、精度差の主因は**潜在ベクトルが情報を運べないこと**と、**潜在ベクトルが凍結モデルにとって分布外の入力であること**の 2 点です。校正するスカラー 2 個では、どちらも直せません。
- retrieval（`PromptRecall`）を有効にすると、出力に `Record` や `green locker` のような元の文の断片が現れますが、正解には届きませんでした。規則ベースの想起で情報を戻しても、prefix が生成を乱す問題は残ります。
- 63 トークンの例では、直近の正確なトークン 16 個に質問文の末尾しか残らず、答えの番号はすでに圧縮側に入っています。局所デコーダが番号を出すには潜在ベクトルから読むしかなく、それができないために崩れます。

## 測定の限界

- モデルは 0.5B の 1 種類だけです。大きなモデルほど分布外の入力に頑健な可能性はあります。
- 問題は合成の 3 桁コード想起 21 問だけです。一般的な文章生成の品質は測っていません。
- CPU、greedy、Q8_0 の条件だけです。速度とメモリは測っていません。
- 公開サンプル（Inkling）の学習済みサイドカーは対象外です。

## 再現手順

リポジトリ直下で、README の手順どおりにワーカーをビルドし、同じ llama.cpp で `llama-simple` もビルドしておきます。Windows では `PYTHONUTF8=1` を設定してください。

```sh
MODEL=qwen2.5-0.5b-instruct-q8_0.gguf
SIMPLE=/path/to/llama-simple

# native（自動校正）と native + retrieval
python shino-engine "$MODEL" --output native.photon
python converter.py convert "$MODEL" native_r32.photon --retrieval-tokens 32

# identity / zero_prefix
python docs/analysis/scripts/ablate_sidecar.py "$MODEL" ablate
python converter.py convert "$MODEL" identity.photon --sidecar ablate/identity.gguf --retrieval-tokens 0
python converter.py convert "$MODEL" zero_prefix.photon --sidecar ablate/zero_prefix.gguf --retrieval-tokens 0

for bundle in native native_r32 identity zero_prefix; do
  for suite in reading boundary; do
    python tests/reading_comparison.py "$MODEL" "$bundle.photon" --llama-simple "$SIMPLE" \
      --suite "$suite" > "${suite}_${bundle}.jsonl"
  done
done
```
