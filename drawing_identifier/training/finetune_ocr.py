"""Fine-tune local handwriting readers on an OCR dataset (``drawid ocr-dataset``):

* **TrOCR** (encoder-decoder line recogniser): full fine-tune, standard recipe;
* **SmolVLM** (tiny local VLM): LoRA through :func:`finetune_vlm`, merged into a
  standalone model folder.

Use the results as consensus engines ``trocr:<out_dir>`` / ``smolvlm:<out_dir>``
(``consensus.extra_engines`` in the config), so the bottom tiers of the cascade
read this particular hand and the expensive models are needed less often.
Ported from the author's finetune_smolvlm_lora.py; needs ``pip install
'drawing-identifier[hf]'`` and, realistically, a GPU.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SMOLVLM_PROMPT = "Transcribe the handwritten words in this image. Return ONLY the words, nothing else. If there are no words, return an empty string."


def _manifest(path: Path) -> list[dict]:
    """The rows of an OCR dataset manifest (``file``, ``text``); empty when the file is missing."""
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_vlm_ocr_jsonl(dataset_dir: str | Path, prompt: str = SMOLVLM_PROMPT) -> tuple[str, str]:
    """manifest.jsonl -> chat samples for :func:`finetune_vlm` (image + prompt -> transcription)."""
    d = Path(dataset_dir)
    names = []
    for src, dst in (("manifest.jsonl", "vlm_ocr_train.jsonl"), ("manifest_val.jsonl", "vlm_ocr_val.jsonl")):
        with open(d / dst, "w", encoding="utf-8") as fh:
            for r in _manifest(d / src):
                fh.write(json.dumps(_chat_sample(r, prompt), ensure_ascii=False) + "\n")
        names.append(dst)
    return names[0], names[1]


def _chat_sample(row: dict, prompt: str) -> dict:
    """One crop as a chat record: the image and the prompt from the user, the true text as the answer."""
    return {"images": [row["file"]], "messages": [{"role": "user", "content": "<image>\n" + prompt}, {"role": "assistant", "content": row["text"]}]}


@dataclass
class OCRTraining:
    """How long and how fast to train a handwriting reader (each model has its own defaults)."""

    epochs: float
    lr: float
    batch_size: int
    max_steps: int = -1  # -1: run the full epochs
    lora_r: int = 16  # SmolVLM only


SMOLVLM_DEFAULTS = OCRTraining(epochs=8, lr=1e-4, batch_size=2)
TROCR_DEFAULTS = OCRTraining(epochs=5, lr=3e-5, batch_size=8)
SMOLVLM_IMAGE_SIDE = 512  # word crops are small: no need for big images


def finetune_smolvlm(dataset_dir: str | Path, base: str = "HuggingFaceTB/SmolVLM-500M-Instruct", out_dir: str | Path = "models/smolvlm-ocr", training: OCRTraining = SMOLVLM_DEFAULTS) -> Path:
    """LoRA fine-tune SmolVLM to transcribe the crops, merged into a standalone model folder."""
    from .finetune_vlm import VLMTrainingOptions, finetune_vlm

    train, val = write_vlm_ocr_jsonl(dataset_dir)
    options = VLMTrainingOptions(
        epochs=training.epochs,
        learning_rate=training.lr,
        batch_size=training.batch_size,
        grad_accum=1,
        lora_r=training.lora_r,
        max_image_side=SMOLVLM_IMAGE_SIDE,
        max_steps=training.max_steps,
        limit=None,
        bf16=True,
        gradient_checkpointing=False,
        train_file=train,
        val_file=val,
        merge=True,
    )
    return finetune_vlm(dataset_dir, base, out_dir, options)


def finetune_trocr(dataset_dir: str | Path, base: str = "microsoft/trocr-base-handwritten", out_dir: str | Path = "models/trocr-ocr", training: OCRTraining = TROCR_DEFAULTS) -> Path:
    """Fully fine-tune TrOCR on the crops (AdamW, shuffled batches); returns the saved model folder."""
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    d = Path(dataset_dir)
    train = _manifest(d / "manifest.jsonl")
    if not train:
        raise ValueError(f"no training rows in {d / 'manifest.jsonl'}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = TrOCRProcessor.from_pretrained(base)
    model = VisionEncoderDecoderModel.from_pretrained(base).to(dev)
    tok = proc.tokenizer
    model.config.decoder_start_token_id = model.config.decoder_start_token_id or tok.cls_token_id or tok.bos_token_id
    model.config.pad_token_id = tok.pad_token_id
    _TrOCRTrainer(model, proc, d, dev, training).run(train)
    out = Path(out_dir)
    model.save_pretrained(out)
    proc.save_pretrained(out)
    return out


class _TrOCRTrainer:
    """The TrOCR training loop: epochs of shuffled batches, stopping early at ``max_steps``."""

    def __init__(self, model, proc, root: Path, device: str, training: OCRTraining):
        """Keep the model, its processor, the dataset folder, the device and the schedule."""
        import torch

        self.model, self.proc, self.root, self.device, self.training = model, proc, root, device, training
        self.opt = torch.optim.AdamW(model.parameters(), lr=training.lr)
        self.step = 0

    def run(self, rows: list[dict]) -> None:
        """Train for the configured epochs (``epochs`` is whole: TrOCR runs complete epochs)."""
        self.model.train()
        for epoch in range(int(self.training.epochs)):
            mean_loss = self._epoch(rows)
            log.info("epoch %d loss %.4f", epoch + 1, mean_loss)
            if self._done():
                break

    def _epoch(self, rows: list[dict]) -> float:
        """One pass over the shuffled rows; returns the mean loss per batch of the full epoch."""
        import torch

        size = self.training.batch_size
        order = torch.randperm(len(rows)).tolist()
        total = 0.0
        for i in range(0, len(order), size):
            total += self._batch([rows[j] for j in order[i : i + size]])
            if self._done():
                break
        return total / max(1, (len(order) + size - 1) // size)

    def _batch(self, rows: list[dict]) -> float:
        """One optimisation step on a batch of crops; padding is left out of the loss."""
        from PIL import Image

        tok = self.proc.tokenizer
        pix = self.proc(images=[Image.open(self.root / r["file"]).convert("RGB") for r in rows], return_tensors="pt").pixel_values.to(self.device)
        labels = tok([r["text"] for r in rows], padding=True, return_tensors="pt").input_ids
        labels[labels == tok.pad_token_id] = -100
        loss = self.model(pixel_values=pix, labels=labels.to(self.device)).loss
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.step += 1
        return float(loss)

    def _done(self) -> bool:
        """Whether ``max_steps`` (when set) has been reached."""
        return 0 < self.training.max_steps <= self.step
