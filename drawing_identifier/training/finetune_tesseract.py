"""Fine-tune Tesseract's LSTM on (segment image, transcription) pairs, so the cheapest
local tier of the consensus learns this particular hand.

Ported from the author's finetune_tesseract.py. Needs the Tesseract *training*
tools (``lstmtraining``, ``combine_tessdata``; on Debian/Ubuntu they come with
``apt install tesseract-ocr``) and a **float** ("best") base model, e.g.
https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata
(the fast/int8 models shipped with most installers cannot be continued).

Mechanics: one WordStr box spanning each crop -> ``tesseract ... lstm.train``
-> .lstmf; ``combine_tessdata -e`` extracts the base LSTM; ``lstmtraining
--continue_from``; ``--stop_training`` writes ``<lang>.traineddata``.
Use the result as engine ``tesseract:psm7:<lang>@<out_dir>``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


def _run(cmd: list[str]) -> str:
    """Run a Tesseract tool (found by :func:`_tool`) single-threaded; its output, or an error with its tail."""
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    cmd = [str(c) for c in cmd]
    cmd[0] = _tool(cmd[0]) or cmd[0]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout + r.stderr


def _tool(name: str) -> str | None:
    """PATH, else next to tesseract.exe (Windows installs the training tools there, off PATH)."""
    from ..transcription.engines import find_tesseract

    found = shutil.which(name)
    if found or name == "tesseract":
        return found or find_tesseract()
    t = find_tesseract()
    if t:
        cand = Path(t).with_name(name + Path(t).suffix)
        if cand.is_file():
            return str(cand)
    return None


def check_tools() -> list[str]:
    """The training tools that cannot be found (empty when training can run)."""
    return [t for t in ("tesseract", "lstmtraining", "combine_tessdata") if _tool(t) is None]


def make_lstmf(image_path: Path, text: str, workdir: Path, name: str) -> Path:
    """One training example: the crop as TIFF, a box file with one WordStr line spanning it, then ``.lstmf``."""
    img = Image.open(image_path).convert("L")
    w, h = img.size
    tif = workdir / f"{name}.tif"
    img.save(tif)
    (workdir / f"{name}.box").write_text(f"WordStr 0 0 {w} {h} 0\t{' '.join(text.split())}\n", encoding="utf-8")
    _run(["tesseract", tif, workdir / name, "--psm", "7", "lstm.train"])
    out = workdir / f"{name}.lstmf"
    if not out.exists():
        raise RuntimeError(f"no .lstmf produced for {image_path}")
    return out


@dataclass
class TesseractTraining:
    """What to train: the new language name, how many iterations, the held-out share and how many crops."""

    lang: str = "eg"
    iterations: int = 400
    val_fraction: float = 0.1
    limit: int | None = None  # use only the first N crops
    progress: bool = True  # print skipped crops, counts and the end of the training log


MIN_EXAMPLES_FOR_VAL = 6  # below this every example trains and none is held out
LOG_TAIL_CHARS = 800


def finetune_tesseract(dataset_dir: str | Path, base_traineddata: str | Path, out_dir: str | Path = "models/tessdata", training: TesseractTraining | None = None) -> Path:
    """Continue the base model's LSTM on the dataset's crops; returns ``<out_dir>/<lang>.traineddata``."""
    t = training or TesseractTraining()
    base = _check_inputs(base_traineddata)
    ds, out = Path(dataset_dir), Path(out_dir)
    lstmf = _make_examples(ds, _read_items(ds, t.limit), out / "_lstmf", t.progress)
    train, val = _split(lstmf, t.val_fraction)
    _write_lists(out, train, val)
    if t.progress:
        print(f"{len(train)} train / {len(val)} eval examples")
    ckpt = _train(base, out, t, has_val=bool(val))
    final = out / f"{t.lang}.traineddata"
    _run(["lstmtraining", "--stop_training", "--continue_from", Path(str(ckpt) + "_checkpoint"), "--traineddata", base, "--model_output", final])
    return final


def _check_inputs(base_traineddata: str | Path) -> Path:
    """Stop early when the training tools or the float base model are missing."""
    missing = check_tools()
    if missing:
        raise RuntimeError(f"missing Tesseract training tools: {missing} (apt install tesseract-ocr, or build tesstrain)")
    base = Path(base_traineddata)
    if not base.is_file():
        raise FileNotFoundError(f"base traineddata not found: {base} (needs a *float* model from tessdata_best)")
    return base


def _read_items(ds: Path, limit: int | None) -> list[dict]:
    """The dataset's manifest rows (``file``, ``text``), the first ``limit`` of them."""
    items = [json.loads(ln) for ln in (ds / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return items[:limit] if limit else items


def _make_examples(ds: Path, items: list[dict], work: Path, progress: bool) -> list[Path]:
    """One ``.lstmf`` per distinct crop (a crop that fails is skipped); stops when none could be made."""
    work.mkdir(parents=True, exist_ok=True)
    lstmf: list[Path] = []
    seen: set[str] = set()
    for i, it in enumerate(items):
        if it["file"] in seen:
            continue  # repeated corrections: one example is enough for lstmtraining
        seen.add(it["file"])
        try:
            lstmf.append(make_lstmf(ds / it["file"], it["text"], work, f"ex{i:05d}"))
        except Exception as e:
            if progress:
                print(f"  skip {it['file']}: {str(e)[:120]}")
    if not lstmf:
        raise RuntimeError("no .lstmf examples were produced")
    return lstmf


def _split(lstmf: list[Path], val_fraction: float) -> tuple[list[Path], list[Path]]:
    """Hold out the first ``val_fraction`` of the examples (at least one) when there are enough of them."""
    n_val = max(1, int(len(lstmf) * val_fraction)) if len(lstmf) >= MIN_EXAMPLES_FOR_VAL else 0
    return lstmf[n_val:] or lstmf, lstmf[:n_val]


def _write_lists(out: Path, train: list[Path], val: list[Path]) -> None:
    """The list files ``lstmtraining`` reads its examples from."""
    (out / "train_list.txt").write_text("\n".join(map(str, train)) + "\n", encoding="utf-8")
    if val:
        (out / "eval_list.txt").write_text("\n".join(map(str, val)) + "\n", encoding="utf-8")


def _train(base: Path, out: Path, t: TesseractTraining, has_val: bool) -> Path:
    """Extract the base LSTM and continue training it; returns the checkpoint prefix."""
    base_lstm = out / "base.lstm"
    _run(["combine_tessdata", "-e", base, base_lstm])
    ckpt = out / "checkpoint" / "finetune"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["lstmtraining", "--continue_from", base_lstm, "--traineddata", base, "--train_listfile", out / "train_list.txt", "--model_output", ckpt, "--max_iterations", str(t.iterations)]
    if has_val:
        cmd += ["--eval_listfile", out / "eval_list.txt"]
    output = _run(cmd)
    if t.progress:
        print(output[-LOG_TAIL_CHARS:])
    return ckpt
