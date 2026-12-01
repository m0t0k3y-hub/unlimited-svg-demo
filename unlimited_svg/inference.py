"""Streaming wrapper around the baidu/Unlimited-SVG Transformers model.

Model loading and preprocessing follow the official model card:
https://huggingface.co/baidu/Unlimited-SVG
"""

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import (
    AutoModel,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

MODEL_NAME = "baidu/Unlimited-SVG"
PROMPT = "<image> SVG:"
CANVAS_SIZE = 2048
MAX_NEW_TOKENS = 30000


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def preprocess(image: Image.Image) -> Image.Image:
    """Pad the image onto a gray 2048x2048 canvas, as the model expects."""
    return ImageOps.pad(
        flatten_alpha(ImageOps.exif_transpose(image)),
        (CANVAS_SIZE, CANVAS_SIZE),
        method=Image.Resampling.BICUBIC,
        color=(127, 127, 127),
    )


class _CountingStreamer(TextIteratorStreamer):
    """TextIteratorStreamer that also counts generated tokens."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generated_tokens = 0
        self._prompt_seen = False

    def put(self, value):
        if self._prompt_seen:
            self.generated_tokens += value.numel()
        self._prompt_seen = True
        super().put(value)


class _StopOnEvent(StoppingCriteria):
    """Stops generation as soon as the event is set (e.g. the user pressed Stop)."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full(
            (input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device,
        )


@dataclass
class Progress:
    text: str
    tokens: int
    elapsed: float
    done: bool


class SVGConverter:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self._original_generate = None
        self._generation_kwargs: dict = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def load(self) -> None:
        if self.model is not None:
            return
        model_path = snapshot_download(self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        options = {"low_cpu_mem_usage": True}
        weights = list(Path(model_path).glob("model*.safetensors"))
        if len(weights) == 1:
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                metadata = shard.metadata()
            if metadata is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

        model = AutoModel.from_pretrained(
            model_path, trust_remote_code=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
        ).eval().cuda()

        # model.infer() hard-codes its generation settings; override them here
        # with the user's choices and inject a streamer.
        self._original_generate = model.generate

        def generate(*args, **kwargs):
            for key in ("temperature", "max_new_tokens", "no_repeat_ngram_size", "streamer"):
                kwargs.pop(key, None)
            kwargs.update(self._generation_kwargs)
            return self._original_generate(*args, **kwargs)

        model.generate = generate
        self.model = model

    def cancel(self) -> None:
        """Stop the generation that is currently running, if any."""
        self._stop.set()

    def stream(
        self,
        image: Image.Image,
        temperature: float = 0.0,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Iterator[Progress]:
        """Convert an image to SVG, yielding the accumulated raw output as it grows."""
        self.load()
        with self._lock, TemporaryDirectory() as directory:
            self._stop.clear()
            prepared = Path(directory) / "input.png"
            preprocess(image).save(prepared)

            streamer = _CountingStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600,
            )
            sampling = (
                {"do_sample": True, "temperature": float(temperature), "top_p": 1.0, "top_k": 0}
                if temperature > 0
                else {"do_sample": False}
            )
            self._generation_kwargs = {
                **sampling,
                "max_new_tokens": int(max_new_tokens),
                "no_repeat_ngram_size": 0,
                "repetition_penalty": 1.0,
                "streamer": streamer,
                "stopping_criteria": StoppingCriteriaList([_StopOnEvent(self._stop)]),
            }

            error: list[BaseException] = []

            def run():
                try:
                    with torch.inference_mode():
                        self.model.infer(
                            self.tokenizer, prompt=PROMPT, image_file=str(prepared),
                            output_path=directory, base_size=CANVAS_SIZE,
                            image_size=CANVAS_SIZE, crop_mode=False, eval_mode=True,
                        )
                except BaseException as exc:  # surface errors to the caller
                    error.append(exc)
                    streamer.end()

            worker = threading.Thread(target=run, daemon=True)
            started = time.perf_counter()
            worker.start()

            text = ""
            try:
                for piece in streamer:
                    text += piece
                    yield Progress(text, streamer.generated_tokens, time.perf_counter() - started, False)
            finally:
                # Also reached when the consumer abandons the generator mid-stream.
                if worker.is_alive():
                    self._stop.set()
                worker.join()
            if error:
                raise error[0]
            yield Progress(text, streamer.generated_tokens, time.perf_counter() - started, True)
