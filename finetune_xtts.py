#!/usr/bin/env python3
# finetune_xtts.py — XTTS v2 fine-tuning with LJS metadata conversion.
#
# Sanitization:
# - All paths via CLI/env; no personal directories.
# - Keeps 1.5–12s clips, caps text length, and patches TTS IO for PyTorch>=2.6.
# - Windows-safe experiment cleanup override removed.
import os, csv, glob, argparse
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, Dict, List
import torch
import torchaudio

from TTS.utils import io as tts_io
_original_load_fsspec = tts_io.load_fsspec
def _patched_load_fsspec(path, map_location=None, cache=False, **kwargs):
    kwargs["weights_only"] = False
    return _original_load_fsspec(path, map_location=map_location, cache=cache, **kwargs)
tts_io.load_fsspec = _patched_load_fsspec

from trainer import Trainer, TrainerArgs
from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.gpt_trainer import (
    GPTArgs, GPTTrainer, GPTTrainerConfig, XttsAudioConfig
)
from TTS.utils.manage import ModelManager

MIN_SEC = 1.5
MAX_SEC = 12.0
MAX_TEXT_CHARS = 220

def ensure(p: Path, what: str):
    if not p.exists():
        raise FileNotFoundError(f"{what} not found: {p}")

def wav_seconds(wav: Path) -> float:
    info = torchaudio.info(str(wav))
    return info.num_frames / info.sample_rate if info.sample_rate else 0.0

def to_id(basename: str) -> str:
    name = basename.replace("\\", "/").split("/")[-1]
    if name.lower().endswith(".wav"):
        name = name[:-4]
    return name

def build_ljs_metadata(dataset_dir: Path,
                       source_meta: str = "metadata.csv",
                       out_name: str = "metadata_ljs.csv",
                       min_s: float = MIN_SEC,
                       max_s: float = MAX_SEC,
                       max_text_len: int = MAX_TEXT_CHARS) -> Path:
    wavs = dataset_dir / "wavs"
    src  = dataset_dir / source_meta
    out  = dataset_dir / out_name

    ensure(wavs, "wavs folder")
    ensure(src, f"{source_meta}")

    kept_rows: List[List[str]] = []
    stats = {"missing":0, "short":0, "long":0, "empty":0, "badcols":0, "kept":0}

    with open(src, "r", encoding="utf-8") as f:
        for line in f:
            cols = line.strip().split("|")
            if len(cols) < 2:
                stats["badcols"] += 1
                continue
            fname_raw = cols[0].strip()
            text = (cols[3] if len(cols) >= 4 else cols[1]).strip()
            if not text:
                stats["empty"] += 1
                continue
            if len(text) > max_text_len:
                text = text[:max_text_len]

            basename = fname_raw.replace("\\", "/").split("/")[-1]
            if not basename.lower().endswith(".wav"):
                basename += ".wav"
            wav = wavs / basename
            if not wav.exists():
                stats["missing"] += 1
                continue

            try:
                dur = wav_seconds(wav)
            except Exception:
                stats["missing"] += 1
                continue

            if dur < min_s:
                stats["short"] += 1
                continue
            if dur > max_s:
                stats["long"] += 1
                continue

            _id = to_id(basename)
            kept_rows.append([_id, text, text])
            stats["kept"] += 1

    if not kept_rows:
        raise RuntimeError("No valid rows after LJS conversion.")

    with open(out, "w", encoding="utf-8", newline="") as f:
        for r in kept_rows:
            f.write("|".join(r) + "\n")

    print(f"[ljs] wrote {len(kept_rows)} rows to {out}")
    print(f"[ljs] filtered: {stats}")
    return out

def add_safe_unpickling_globals():
    try:
        from torch.serialization import add_safe_globals
        from TTS.tts.configs.xtts_config import XttsConfig
        try:
            from TTS.config.shared_configs import BaseAudioConfig
            add_safe_globals([XttsConfig, BaseAudioConfig])
        except Exception:
            add_safe_globals([XttsConfig])
    except Exception:
        pass

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=os.getenv("DATASET_DIR", "./my_voice_model/dataset"))
    ap.add_argument("--pretrained-dir", default=os.getenv("PRETRAINED_DIR", "./pretrained"))
    ap.add_argument("--output-root", default=os.getenv("OUTPUT_ROOT", "./runs"))
    ap.add_argument("--aux-cache-dir", default=os.getenv("AUX_CACHE_DIR", "./cache"))
    ap.add_argument("--language", default=os.getenv("LANGUAGE", "en"))
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument("--save-step", type=int, default=10_000)
    ap.add_argument("--start-with-eval", action="store_true")
    ap.add_argument("--wd-only-weights", action="store_true", default=True)
    return ap.parse_args()

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset_dir    = Path(args.dataset_dir)
    pretrained_dir = Path(args.pretrained_dir)
    out_root       = Path(args.output_root)
    aux_cache_dir  = Path(args.aux_cache_dir)
    run_name       = f"xtts_gpt_ft_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir        = out_root / run_name

    ensure(dataset_dir, "dataset dir")
    ensure(dataset_dir / "metadata.csv", "metadata.csv")
    ensure(dataset_dir / "wavs", "wavs folder")

    ljs_meta = build_ljs_metadata(dataset_dir, source_meta="metadata.csv",
                                  out_name="metadata_ljs.csv",
                                  min_s=MIN_SEC, max_s=MAX_SEC, max_text_len=MAX_TEXT_CHARS)

    xtts_checkpoint = Path(pretrained_dir) / "model.pth"
    tokenizer_file  = Path(pretrained_dir) / "vocab.json"
    ensure(Path(pretrained_dir), "pretrained dir")
    ensure(xtts_checkpoint, "XTTS checkpoint (model.pth)")

    aux_cache_dir.mkdir(parents=True, exist_ok=True)
    to_get = []
    mel_norm_file = aux_cache_dir / "mel_stats.pth"
    dvae_ckpt     = aux_cache_dir / "dvae.pth"
    if not mel_norm_file.exists():
        to_get.append("https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/mel_stats.pth")
    if not dvae_ckpt.exists():
        to_get.append("https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/dvae.pth")
    if not tokenizer_file.exists():
        tokenizer_file = aux_cache_dir / "vocab.json"
        if not tokenizer_file.exists():
            to_get.append("https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/vocab.json")
    if to_get:
        print(" > Downloading required XTTS support files...")
        ModelManager._download_model_files([str(u) for u in to_get], str(aux_cache_dir), progress_bar=True)
        if not tokenizer_file.exists():
            tf = aux_cache_dir / "vocab.json"
            ensure(tf, "Downloaded vocab.json")
            tokenizer_file = tf

    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTTrainerConfig, XttsAudioConfig, GPTArgs
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTTrainer

    gpt_num_audio_tokens, gpt_start_audio_token, gpt_stop_audio_token = 8194, 8192, 8193

    ds_cfg = BaseDatasetConfig(
        formatter       = "ljspeech",
        dataset_name    = "ljspeech",
        path            = str(dataset_dir),
        meta_file_train = Path(ljs_meta).name,
        language        = args.language,
    )

    model_args = GPTArgs(
        min_conditioning_length = int(MIN_SEC * 22050),
        max_conditioning_length = int(MAX_SEC * 22050),
        max_wav_length          = int((MAX_SEC + 2.0) * 22050),
        max_text_length         = MAX_TEXT_CHARS,
        mel_norm_file   = str(mel_norm_file),
        dvae_checkpoint = str(dvae_ckpt),
        xtts_checkpoint = str(xtts_checkpoint),
        tokenizer_file  = str(tokenizer_file),
        gpt_num_audio_tokens  = gpt_num_audio_tokens,
        gpt_start_audio_token = gpt_start_audio_token,
        gpt_stop_audio_token  = gpt_stop_audio_token,
        gpt_use_masking_gt_prompt_approach = True,
        gpt_use_perceiver_resampler        = True,
    )

    audio_cfg = XttsAudioConfig(
        sample_rate        = 22050,
        dvae_sample_rate   = 22050,
        output_sample_rate = 24000,
    )

    cfg = GPTTrainerConfig(
        output_path       = str(out_dir),
        run_name          = run_name,
        project_name      = "XTTS_trainer",
        run_description   = "XTTS GPT fine-tune (LJS metadata, local-only)",
        dashboard_logger  = "tensorboard",
        logger_uri        = None,
        model_args        = model_args,
        audio             = audio_cfg,
        batch_size              = args.batch_size,
        eval_batch_size         = args.batch_size,
        batch_group_size        = 48,
        num_loader_workers      = 0,
        num_eval_loader_workers = 0,
        print_step        = 50,
        plot_step         = 100,
        log_model_step    = 1000,
        save_step         = args.save_step,
        save_n_checkpoints= 1,
        save_checkpoints  = True,
        optimizer                   = "AdamW",
        optimizer_wd_only_on_weights= args.wd_only_weights,
        optimizer_params            = {"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr                          = args.learning_rate,
        lr_scheduler                = "MultiStepLR",
        lr_scheduler_params         = {"milestones": [900000, 2700000, 5400000], "gamma": 0.5, "last_epoch": -1},
        mixed_precision = (device != "cpu"),
        precision       = "fp16" if device != "cpu" else "fp32",
        datasets        = [ds_cfg],
        test_sentences  = [],
    )

    sample_wavs = list((dataset_dir / "wavs").glob("*.wav"))
    if sample_wavs:
        ref = str(sample_wavs[0])
        cfg.test_sentences = [
            {"text": "This is a quick test sentence for XTTS fine-tuning.", "speaker_wav": [ref], "language": args.language},
            {"text": "It took me quite a long time to develop a voice, and now I will not be silent.", "speaker_wav": [ref], "language": args.language},
        ]

    model = GPTTrainer.init_from_config(cfg)

    train_samples, eval_samples = load_tts_samples(cfg.datasets, eval_split=True, eval_split_max_size=1, eval_split_size=0.013)
    if not eval_samples:
        print("[eval] No eval samples; falling back to small subset from train.")
        train_samples, _ = load_tts_samples(cfg.datasets, eval_split=False)
        eval_samples = train_samples[:min(16, len(train_samples))]

    if len(train_samples) < 2:
        raise RuntimeError("Need at least 2 valid training samples after conversion.")

    trainer = Trainer(
        TrainerArgs(
            restore_path=None,
            skip_train_epoch=False,
            start_with_eval=args.start_with_eval,
            grad_accum_steps=args.grad_accum_steps,
        ),
        cfg,
        output_path=str(out_dir),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )

    print(f"Device: {device}. Mixed precision: {cfg.mixed_precision}.")
    print(f"Run dir: {out_dir}")
    trainer.fit()

if __name__ == "__main__":
    main()
