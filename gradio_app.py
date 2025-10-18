#!/usr/bin/env python3
"""
Gradio UI for the Local Voice Cloner (privacy-first, XTTS v2).

- Wraps utilities from scripts/infer_xtts.py to avoid reloading the model each time.
- No personal paths; everything is configurable via the UI.
- Runs fully local. If vocab.json is missing and your machine is offline, place it under:
    - ./cache/vocab.json or ./pretrained/vocab.json
"""

from __future__ import annotations
import os, sys, shutil
from pathlib import Path
from typing import Optional, Tuple, List

import gradio as gr
import numpy as np
import torch

# Ensure we can import the existing infer utilities
HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import infer_xtts as infer  # reuse helpers + XttsConfig/Xtts

AUX_CACHE_DIR = Path(os.getenv("AUX_CACHE_DIR", HERE / "cache")).resolve()
PRETRAINED_DIR = Path(os.getenv("PRETRAINED_DIR", HERE / "pretrained")).resolve()
RUNS_DIR = Path(os.getenv("OUTPUT_ROOT", HERE / "runs")).resolve()

DEFAULT_LANGUAGE = os.getenv("LANGUAGE", "en")

def _latest_run_dir(runs_dir: Path) -> Optional[Path]:
    if not runs_dir.exists():
        return None
    dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    if not dirs:
        return None
    return max(dirs, key=lambda p: p.stat().st_mtime)

class Session:
    """Holds model + config; caches across UI calls."""
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.config = None
        self.run_dir: Optional[Path] = None
        self.vocab_path: Optional[Path] = None
        self.checkpoint_path: Optional[Path] = None

    def ensure_loaded(self, run_dir_str: str, vocab_override: Optional[str] = None):
        run_dir = Path(run_dir_str).expanduser().resolve()
        if not run_dir.exists():
            raise gr.Error(f"Run directory does not exist: {run_dir}")

        # Only reload if the run dir changed
        if self.model is not None and self.run_dir == run_dir:
            return

        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            raise gr.Error(f"config.json not found in: {run_dir}")

        ckpt_file = infer.pick_checkpoint(run_dir)
        vocab_path = infer.find_or_fetch_vocab(run_dir, vocab_override)

        # Load config + model
        config = infer.XttsConfig()
        config.load_json(str(cfg_path))

        model = infer.Xtts.init_from_config(config).to(self.device)
        model.load_checkpoint(
            config,
            checkpoint_dir=str(ckpt_file.parent),
            checkpoint_path=str(ckpt_file),
            vocab_path=str(vocab_path),
            eval=True,
            use_deepspeed=False,
            strict=False,
        )

        self.model = model
        self.config = config
        self.run_dir = run_dir
        self.vocab_path = vocab_path
        self.checkpoint_path = ckpt_file

def do_infer(session: Session,
             text: str,
             speaker_wavs: List[str],
             language: str,
             temperature: float,
             length_scale: float,
             repetition_penalty: float,
             cond_len: float,
             randomize: bool,
             ) -> Tuple[str, str]:
    if not text or not text.strip():
        raise gr.Error("Please enter text to speak.")
    if not speaker_wavs:
        raise gr.Error("Please upload at least one reference audio file.")

    # Prepare references
    refs = infer.prepare_reference_wavs(speaker_wavs)

    # Conditioning
    gpt_latent, spk_embed = infer.call_get_conditioning_latents(
        session.model, refs, cond_len=cond_len, randomize=randomize
    )

    # Inference
    out = infer.call_inference(
        session.model, text, language, gpt_latent, spk_embed,
        temperature=temperature, length_scale=length_scale, repetition_penalty=repetition_penalty
    )

    sr_default = getattr(getattr(session.config, "audio", None), "output_sample_rate", 24000)
    wav, sr = infer.extract_audio_and_sr(out, default_sr=sr_default)

    # Save to disk (under ./out/ for convenience)
    out_dir = HERE / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tts_out.wav"
    infer.save_audio(out_path, wav, sr)

    meta = (
        f"Run: {session.run_dir.name}\n"
        f"Checkpoint: {session.checkpoint_path.name}\n"
        f"Vocab: {session.vocab_path.name if session.vocab_path else 'n/a'}\n"
        f"SR: {sr}\n"
        f"Refs: {', '.join(Path(r).name for r in refs)}"
    )
    return str(out_path), meta

# --------- UI ---------

with gr.Blocks(title="Local Voice Cloner (XTTS v2)") as demo:
    gr.Markdown("# Local Voice Cloner (XTTS v2)\nRun fully local. No uploads required.\n\n"
                "> Tip: place XTTS v2 pretrained files under `./pretrained/` and support files (vocab.json, dvae.pth, mel_stats.pth) under `./cache/`.\n")

    session = gr.State(Session())

    with gr.Row():
        run_dir = gr.Textbox(
            label="Run directory (with config.json & checkpoints)",
            value=str(_latest_run_dir(RUNS_DIR) or RUNS_DIR),
            placeholder=str(RUNS_DIR / "xtts_gpt_ft_YYYYMMDD_HHMMSS"),
        )
        vocab_override = gr.Textbox(
            label="Optional vocab.json path (leave empty to auto-find)",
            value="",
            placeholder=str(AUX_CACHE_DIR / "vocab.json"),
        )

    with gr.Row():
        language = gr.Textbox(label="Language", value=DEFAULT_LANGUAGE)
        temperature = gr.Slider(0.0, 1.2, value=0.5, step=0.05, label="Temperature")
        length_scale = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Length scale")
        repetition_penalty = gr.Slider(1.0, 15.0, value=10.0, step=0.5, label="Repetition penalty")
        cond_len = gr.Slider(2.0, 12.0, value=8.0, step=0.5, label="Conditioning seconds")
        randomize = gr.Checkbox(value=False, label="Randomize conditioning (off = more stable voice)")

    text = gr.Textbox(label="Text to speak", lines=4, placeholder="Paste your paragraph here...")
    refs = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Reference audio (upload or record)",
                    show_label=True, interactive=True, streaming=False)

    with gr.Row():
        load_btn = gr.Button("1) Load/Reload Model")
        run_btn = gr.Button("2) Generate")

    out_audio = gr.Audio(type="filepath", label="Output Audio", interactive=False)
    out_meta = gr.Textbox(label="Details", lines=6)

    def _load(session: Session, run_dir_str: str, vocab: str):
        v = vocab if vocab.strip() else None
        session.ensure_loaded(run_dir_str, vocab_override=v)
        return session, f"Loaded run: {Path(run_dir_str).name} on device: {session.device}"

    load_info = gr.Textbox(label="Load status", interactive=False)

    load_btn.click(
        _load,
        inputs=[session, run_dir, vocab_override],
        outputs=[session, load_info]
    )

    def _generate(session: Session, text: str, ref_path: str, language: str,
                  temperature: float, length_scale: float, repetition_penalty: float,
                  cond_len: float, randomize: bool):
        if session.model is None:
            raise gr.Error("Please load the model first.")
        refs = [ref_path] if ref_path else []
        out_path, meta = do_infer(session, text, refs, language, temperature, length_scale, repetition_penalty, cond_len, randomize)
        return out_path, meta

    run_btn.click(
        _generate,
        inputs=[session, text, refs, language, temperature, length_scale, repetition_penalty, cond_len, randomize],
        outputs=[out_audio, out_meta]
    )

if __name__ == "__main__":
    # Local-only by default
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
