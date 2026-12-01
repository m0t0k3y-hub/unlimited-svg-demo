# Unlimited SVG Demo

[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) を使って、画像を構造化された編集可能な SVG に変換する Gradio デモです。

## 機能

- 画像をアップロードして SVG に変換(入力は 2048×2048 に余白付きでリサイズ、透過部分は白で合成)
- 生成中の SVG をリアルタイムにプレビュー(未完成の SVG も閉じタグを補って描画)
- 画像の種類ごとの temperature プリセット(図面・図表・ロゴ 0.0 / イラスト 0.3 / 写真 0.6)
- 停止ボタン(GPU 上の生成も即座に止まります)
- SVG コードの表示とダウンロード

## 必要環境

- x86-64 Linux、NVIDIA GPU(BF16 対応、RTX 4090 で動作確認済み)
- Python 3.12、[uv](https://docs.astral.sh/uv/)

## セットアップと起動

```bash
uv sync
uv run python app.py            # http://127.0.0.1:7860
```

初回起動時にモデル重み(約 6GB)が Hugging Face のキャッシュにダウンロードされます。

| オプション | 説明 |
| --- | --- |
| `--host` / `--port` | 待ち受けアドレスとポート(既定: `127.0.0.1:7860`) |
| `--share` | gradio.live の公開リンクを発行 |
| `--lazy-load` | 起動時ではなく最初のリクエスト時にモデルを読み込む |

## 構成

```
app.py                      Gradio UI
unlimited_svg/inference.py  モデル読み込み・前処理・ストリーミング推論
unlimited_svg/svg_utils.py  SVG の抽出・未完成 SVG の補完・プレビュー用 HTML
examples/                   サンプル画像(scripts/make_examples.py で生成)
tests/                      svg_utils のテスト
```

モデルの読み込みと前処理は公式モデルカードの Transformers 版コードに準拠しています。
依存バージョンもモデルカードに合わせていますが、Pillow のみ Gradio の制約(`<13`)により 12.3.0 です。

## 開発フロー

GitFlow に従います: `main`(リリース)/ `develop`(統合)/ `feature/*` / `release/*` / `hotfix/*`。

## ライセンス

モデル: MIT(baidu/Unlimited-SVG)
