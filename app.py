"""Gradio demo for baidu/Unlimited-SVG: convert any image into an editable SVG."""

import argparse
import tempfile
import time
from pathlib import Path

import gradio as gr

from unlimited_svg.inference import MAX_NEW_TOKENS, SVGConverter
from unlimited_svg.svg_utils import (
    close_partial_svg,
    extract_complete_svg,
    is_valid_svg,
    svg_to_img_tag,
)

EXAMPLES_DIR = Path(__file__).parent / "examples"
OUTPUT_DIR = Path(tempfile.mkdtemp(prefix="unlimited-svg-"))
UI_REFRESH_SECONDS = 0.3

PRESETS = {
    "図面・図表・ロゴ": 0.0,
    "イラスト": 0.3,
    "写真・自然画像": 0.6,
}

converter = SVGConverter()

EMPTY_PREVIEW = '<div class="svg-preview empty">ここに生成中のSVGが表示されます</div>'

CSS = """
.svg-preview {
  display: flex; align-items: center; justify-content: center;
  min-height: 480px; padding: 12px; border-radius: 8px;
  background-color: #fff;
  background-image:
    linear-gradient(45deg, #eee 25%, transparent 25%),
    linear-gradient(-45deg, #eee 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, #eee 75%),
    linear-gradient(-45deg, transparent 75%, #eee 75%);
  background-size: 20px 20px;
  background-position: 0 0, 0 10px, 10px -10px, -10px 0;
}
.svg-preview img { max-width: 100%; max-height: 640px; }
.svg-preview.empty { color: #888; background-image: none; border: 1px dashed #ccc; }
"""


def preview_html(svg: str | None) -> str:
    if not svg:
        return EMPTY_PREVIEW
    return f'<div class="svg-preview">{svg_to_img_tag(svg)}</div>'


def status_line(tokens: int, elapsed: float, note: str) -> str:
    rate = tokens / elapsed if elapsed > 0 else 0.0
    return f"**{note}** — {tokens:,} tokens / {elapsed:.1f} s ({rate:.1f} tok/s)"


def save_svg(svg: str) -> str:
    path = OUTPUT_DIR / f"unlimited-svg-{time.strftime('%Y%m%d-%H%M%S')}.svg"
    path.write_text(svg, encoding="utf-8")
    return str(path)


def convert(image, temperature, max_new_tokens):
    if image is None:
        raise gr.Error("画像をアップロードしてください。")

    last_preview = EMPTY_PREVIEW
    last_refresh = 0.0
    progress = None
    yield last_preview, "**モデルを準備中…**", "", gr.update(value=None, visible=False)

    for progress in converter.stream(image, temperature, max_new_tokens):
        now = time.perf_counter()
        if progress.done or now - last_refresh < UI_REFRESH_SECONDS:
            continue
        last_refresh = now
        partial = close_partial_svg(progress.text)
        if partial and is_valid_svg(partial):
            last_preview = preview_html(partial)
        yield (
            last_preview,
            status_line(progress.tokens, progress.elapsed, "生成中…"),
            progress.text,
            gr.update(),
        )

    if progress is None:
        return
    svg = extract_complete_svg(progress.text)
    if svg is not None:
        note = "完了"
    else:
        # Generation stopped early (token limit or Stop): keep the repaired partial SVG.
        svg = close_partial_svg(progress.text)
        if svg is None or not is_valid_svg(svg):
            yield (
                last_preview,
                status_line(progress.tokens, progress.elapsed, "SVGを取得できませんでした"),
                progress.text,
                gr.update(value=None, visible=False),
            )
            return
        note = "未完了のSVGを補完して出力しました(トークン上限または停止)"
    yield (
        preview_html(svg),
        status_line(progress.tokens, progress.elapsed, note),
        svg,
        gr.update(value=save_svg(svg), visible=True),
    )


def stop():
    converter.cancel()


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Unlimited SVG Demo") as demo:
        gr.Markdown(
            "# Unlimited SVG Demo\n"
            "[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) で"
            "画像を構造化された編集可能なSVGに変換します。"
            "入力画像は 2048×2048 に余白付きでリサイズされます。"
        )
        with gr.Row():
            with gr.Column(scale=2):
                image = gr.Image(label="入力画像", type="pil", image_mode=None, height=420)
                preset = gr.Radio(
                    list(PRESETS), value="図面・図表・ロゴ", label="画像の種類",
                    info="種類に合わせて temperature を設定します",
                )
                with gr.Accordion("詳細設定", open=False):
                    temperature = gr.Slider(
                        0.0, 1.0, value=0.0, step=0.05, label="Temperature",
                        info="0 = 決定的(図面向き)/ 0.5〜0.8 = 写真向き",
                    )
                    max_new_tokens = gr.Slider(
                        1024, MAX_NEW_TOKENS, value=MAX_NEW_TOKENS, step=1024,
                        label="最大トークン数",
                    )
                with gr.Row():
                    run_btn = gr.Button("SVGに変換", variant="primary")
                    stop_btn = gr.Button("停止", variant="stop")
                if EXAMPLES_DIR.is_dir():
                    examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.png"))
                    if examples:
                        gr.Examples(examples, inputs=image, label="サンプル")
            with gr.Column(scale=3):
                status = gr.Markdown("**待機中**")
                with gr.Tabs():
                    with gr.Tab("プレビュー"):
                        preview = gr.HTML(EMPTY_PREVIEW)
                    with gr.Tab("SVGコード"):
                        code = gr.Code(label="SVG", language="html", lines=24, max_lines=40)
                download = gr.DownloadButton("SVGをダウンロード", visible=False)

        preset.change(lambda name: PRESETS[name], preset, temperature)
        event = run_btn.click(
            convert,
            [image, temperature, max_new_tokens],
            [preview, status, code, download],
            concurrency_limit=1,
        )
        stop_btn.click(stop, None, None, cancels=[event])
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public gradio.live link")
    parser.add_argument("--lazy-load", action="store_true", help="Load the model on first request")
    args = parser.parse_args()

    if not args.lazy_load:
        print("Loading baidu/Unlimited-SVG ...", flush=True)
        converter.load()

    build_demo().queue(max_size=16).launch(
        server_name=args.host, server_port=args.port, share=args.share,
        css=CSS, allowed_paths=[str(OUTPUT_DIR)],
    )


if __name__ == "__main__":
    main()
