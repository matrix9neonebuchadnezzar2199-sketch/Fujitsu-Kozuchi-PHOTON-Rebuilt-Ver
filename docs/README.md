# PHOTON Rebuilt 分析資料

PHOTON Rebuilt（α1.1.1、コミット `3df2946`）を、PHOTON 原論文と関連論文に照らして読み、実測した結果です。コードの変更は含みません。

## 要点

- Rebuilt は、学習済み LLM を凍結したまま原論文の階層構造を後付けする実装です。原論文はエンコーダとデコーダを同時に学習することで潜在ベクトルの受け渡しを成立させており、Rebuilt にはこれに相当する学習がありません。
- Qwen2.5-0.5B-Instruct で測ると、圧縮が 1 回でも入った読解問題は全問不正解でした。校正前のサイドカーでも同じで、prefix の潜在ベクトルを消すと出力の形だけが戻ります。精度差の主因は校正値ではなく、階層処理の構造です。
- ネイティブ校正は、検証 NLL が初期点より悪い点を書き出すことがあります。I-PRP 論文の非劣化の考え方は、この校正探索に当てはまります。

## 目次

| # | 資料 | 内容 |
|---|---|---|
| 01 | [原論文と Rebuilt の対応](analysis/01-paper-vs-rebuilt.md) | 部品ごとの対応表と、その差が品質と効率に与える影響 |
| 02 | [コード構成と処理の流れ](analysis/02-code-walkthrough.md) | ファイルの役割、変換と推論の流れ、`hiergen()` の 1 ステップ、校正の 2 経路 |
| 03 | [実測: Qwen2.5-0.5B での読解と校正の切り分け](analysis/03-measurements-qwen2.5-0.5b.md) | 読解・64 トークン境界の両スイートと、校正値を変えたアブレーション。再現手順つき |
| 04 | [問題点と改善提案](analysis/04-findings-and-proposals.md) | F1〜F9 の問題点と P1〜P8 の提案、品質改善の受け入れ条件 |
| 05 | [I-PRP 論文の適用可能性](analysis/05-i-prp-applicability.md) | 組合せ最適化の後処理 I-PRP を、ネイティブ校正の探索に移す設計の素案 |

再現用スクリプト: [analysis/scripts/ablate_sidecar.py](analysis/scripts/ablate_sidecar.py)（校正値だけを変えたサイドカーを作る）

## 参照した資料

- 原論文: Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, ACL 2026（[ACL Anthology](https://aclanthology.org/2026.acl-long.1778/) / [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)）
- 関連論文: Yuma Ichikawa, *Don't Waste the Population: Post-Anneal Refinement for Combinatorial Optimization*（[arXiv:2611.33766](https://arxiv.org/abs/2611.33766)）
- 公開告知: [【速報】富士通のPHOTONの再構築、GitHubで公開しました！！！](https://note.com/kiyo_shin/n/n9853cfcccec1)（Kiyoyuki Shingu、2026-12-07）
- 先行する診断: [PR #4](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/4)（読解比較）、[PR #6](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/6)（64 トークン境界）
