# 02. コード構成と処理の流れ

- 対象コミット: `3df2946`（α1.1.1）。行番号はこのコミットのものです。
- 作成日: 2026-12-07

## ファイルの役割

| ファイル | 役割 |
|---|---|
| `shino-engine` / `photon.py` | CLI の入口。引数なしまたは GGUF のパスで変換、`chat` で対話推論 |
| `converter.py` | GGUF の検査、分割 GGUF の結合、互換性チェック、サイドカーの検索または校正、`.photon` の書き出し。`run` サブコマンドで単発推論 |
| `bundle.py` | `.photon` コンテナの書き込み・検証・キャッシュ展開（形式は `PHOTON-FORMAT.md`） |
| `calibrate.py` | PyTorch 校正（Transformers で GGUF を読み、サイドカーだけを勾配で学習） |
| `calibrate_native.py` | ネイティブ校正（ワーカーで NLL を測り、スカラー 2 個を座標探索） |
| `calibration_data.py` | 校正データの読み込み・トークン化、サイドカー GGUF の書き出し |
| `src/convert_unlock.cpp` | ネイティブワーカー本体（llama.cpp にリンク）。JSON Lines で Python 側と通信 |
| `src/hiergen_model.h` | portable 形式の階層（`LearnedHierarchy`）と生成ループ `hiergen()` |
| `src/photon_retrofit.h` | `inkling2-photon-retrofit-v1〜v3` 形式の 2 階層レトロフィットと診断 |
| `runtime/` | ベンチマーク向け JSON Lines ワーカーの別系統（Linux CUDA、来歴ハッシュ付き） |
| `tests/smoke.py` | 合成の極小 Llama / Qwen2 モデルで変換と推論の経路を通すテスト |
| `tests/reading_comparison.py` | 元 GGUF（`llama-simple`）と HierGen の読解比較（PR #4, #6） |

## 変換の流れ

1. `photon.py main()` が `converter.py convert` を子プロセスで起動します（`photon.py:156-166`）。サイドカーの検索先には、GGUF と同じディレクトリに加えて、開発者ローカルのパス `~/ShinoEngine/artifacts/inkling-nipek-photon/hiergen-completion-pilot` が存在すれば追加されます。
2. 分割 GGUF なら一時ファイルへ再量子化せずに結合します（`converter.py:84-106`）。
3. ワーカーの `check-portable` で、トークン ID 入力と埋め込みベクトル入力のロジットが一致するかを確かめます（`convert_unlock.cpp:1616-1684`）。一致しないモデルは、層ごとのトークン埋め込みを持つ場合だけ「潜在入力がロジットに影響するか」を確かめて通します。このチェックは**入力経路の互換性**の確認であり、潜在ベクトルが意味を持つことの確認ではありません。
4. 元 GGUF の SHA-256 が一致するサイドカーを探します（`converter.py:129-147`）。なければ合成データを自動生成して校正します（`auto_corpus`、`converter.py:256-295`）。
5. マニフェストを作って `.photon` に詰めます（`converter.py:227-238`）。校正した場合の `retrieval_tokens` は 0、既存サイドカーを使った場合は 32 です（`converter.py:228`）。

## 推論の流れ

1. `photon.py chat` が `bundle.resolve()` で `.photon` を検証し、キャッシュへ展開します（`bundle.py:124-151`）。
2. ワーカーを `serve-internal` で起動し、1 行目にマニフェスト、以降は 1 行 1 リクエストの JSON を送ります。ストリーム時はワーカーが `{"piece": [bytes]}` を出し、Python が `continue` を返します（`photon.py:52-110`、`convert_unlock.cpp:1749-1774`）。
3. `Runtime` がマニフェストの `format` で経路を選びます（`convert_unlock.cpp:1318-1366`）。

| `format` | 経路 | 公開変換器で作れるか |
|---|---|---|
| `photon-hiergen-portable-v1` | `LearnedHierarchy` + `hiergen()` | 作れる（唯一） |
| `inkling2-photon-hiergen-v5` | 同上 | 作れない（Inkling 専用の旧形式） |
| `inkling2-photon-retrofit-v1〜v3` | `RetrofitHierarchy` + `generate_retrofit()` | 作れない |
| `inkling2-photon-verified-v4` | `recgen()` で下書きを作り、元モデルで検証する投機的デコード | 作れない |
| その他（reuse 系） | `recgen()` | 作れない |

ワーカーのコードの相当部分（retrofit、投機的デコード、多数のオフライン診断）は、公開変換器の出力からは到達しません。

## `hiergen()` の 1 ステップ

`src/hiergen_model.h:257-396`。portable 形式の推論はすべてここを通ります。

1. **プロンプトの分割**: 末尾 `prompt_tail_tokens`（既定 16）を「正確な直近トークン」として残し、それより前を `archive` とします。先頭の端数は左詰めの部分チャンクになります（`:267-275`）。
2. **要約**: `archive` をチャンクごとに `summarize()` で 1 本のベクトルにします（`:80-117`）。中身は、正規化したトークン埋め込みの softmax 重み付き平均（チャンク内位置の重み＋任意の salience）と、4 グループ平均からの低ランク補正（`chunk_up · chunk_down`）の和を、RMS で揃えたものです。文脈化された隠れ状態ではなく、**入力埋め込みの平均**です。
3. **粗いエンコーダ**: 要約ベクトル列を、元の LLM の `coarse` セッションに `inputs_embeds` として流します（`:313-322`）。
4. **局所デコーダの準備**（`apply_parent`、`:292-310`）: `local` セッションをリセットし、`coarse` の最終隠れ状態を `condition()` で 4 行の prefix に変換して入れ、必要なら想起トークンと直近の指示文を足します。
5. **生成**: `local` からトークンを出し、正確なトークン列 `current` が `chunk + rolling_tail` に達したら、先頭 `chunk` 個を要約して `coarse` に 1 ステップ追加し、`local` を作り直します（`:367-378`）。プロンプトが短く `coarse` が空のまま生成が境界をまたぐ場合は、初回だけ `chunk - prompt_tail` 個を要約します（`:278`、`:368-371`）。

局所デコーダが「圧縮済みの内容」に触れる経路は、prefix の 4 行と、想起で戻したトークンだけです。

## 補助機構

- **`PromptRecall`**（`convert_unlock.cpp:513-1022`）: プロンプト末尾の質問文（`?` / `？` を探す）から語を取り、圧縮済みの範囲で語の一致が多い窓や行を探して、元のトークンを局所窓に戻します。日本語の除外表現（「は除外」「を使わない」など）、`【】` や `[]` の見出し、`ABC-123` 形式の参照番号を扱う規則を含みます。
- **ツール宣言と直近ターンの保持**（`hiergen_model.h:164-255`）: Inkling のチャット形式（`<|message_user|>` など）を前提に、ツール宣言と直近の呼び出し・結果の組を局所窓に残します。portable 形式の一般モデルでは `tool_context_tokens = 0` です。

## 校正の 2 経路

| 経路 | 学習対象 | 手順 | 備考 |
|---|---|---|---|
| ネイティブ（`calibrate_native.py`） | プーリングの傾き、prefix ゲインの**スカラー 2 個** | 初期点 `(0, 1)` から、偶数ステップは傾き ±0.35、奇数ステップはゲイン ±0.15 の 3 候補を、**訓練例 1 件**の NLL で比べて選ぶ。8 ステップ | 低ランク行列とバイアスはゼロのまま。NLL はワーカーの `calibrate-portable` が `hiergen()` を教師強制で回して測る |
| PyTorch（`calibrate.py`） | サイドカーの全パラメータ | AdamW、lr 3e-4、8 ステップ。訓練例は 1 ステップに 1 件 | 上り射影は初期値ゼロ。学習時の入力列に、推論時に足される直近指示文や想起トークンが含まれない |

どちらも、既定の学習データは `auto_corpus` の合成テンプレート 1 種類（「Inventory record: the active package code is NNN. … Question: What is the active package code?」）です。訓練 8 件と検証 4 件はコード番号が違うだけです。
