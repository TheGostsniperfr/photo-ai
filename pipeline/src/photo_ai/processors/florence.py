"""Florence-2 multi-task: captions and OCR. Supports single and batch inference."""

from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
import torch
import re


TASK_CAPTION = "<MORE_DETAILED_CAPTION>"
TASK_OCR = "<OCR>"

_SPECIAL_TOKENS = re.compile(r"</?s>|<pad>|</?poly>|<loc_\d+>")


def _strip_tokens(text: str) -> str:
    return _SPECIAL_TOKENS.sub("", text).strip()


class FlorenceProcessor:
    def __init__(self, model_name: str = "microsoft/Florence-2-large", device: str | None = None):
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self._dtype,
            trust_remote_code=True,
            attn_implementation="eager",
        ).to(self._device)
        self._model.eval()

    def _run_batch(self, images: list[Image.Image], task: str) -> list[str]:
        inputs = self._processor(
            text=[task] * len(images),
            images=images,
            return_tensors="pt",
            padding=True,
        ).to(self._device, self._dtype)
        with torch.inference_mode():
            ids = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=512,
                num_beams=1,
            )
        return self._processor.batch_decode(ids, skip_special_tokens=False)

    def process_batch(self, paths: list[Path]) -> list[dict]:
        images = [Image.open(p).convert("RGB") for p in paths]
        sizes = [img.size for img in images]

        captions_raw = self._run_batch(images, TASK_CAPTION)
        ocr_raw = self._run_batch(images, TASK_OCR)

        results = []
        for i, size in enumerate(sizes):
            caption = self._processor.post_process_generation(
                captions_raw[i], task=TASK_CAPTION, image_size=size
            ).get(TASK_CAPTION, "")

            ocr = self._processor.post_process_generation(
                ocr_raw[i], task=TASK_OCR, image_size=size
            ).get(TASK_OCR, "")

            # Florence-2 has no tagging task: an unknown prompt makes it emit location tokens.
            results.append({
                "caption": _strip_tokens(caption),
                "tags": [],
                "ocr_text": _strip_tokens(ocr) or None,
            })

        return results

    def process(self, path: Path) -> dict:
        return self.process_batch([path])[0]
