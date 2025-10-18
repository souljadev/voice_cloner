# Local Voice Cloner (Privacy‑First, XTTS v2)

A small, local‑only voice cloning project. I built this to learn how modern TTS works **and** to keep a current recording of my own eulogy—updated every ~6 months—without uploading my voice to third‑party services. Everything runs on your machine.

> **Ethical note**: Use cloned voices responsibly and with consent. Don’t impersonate, defraud, or mislead.

---

## Why this exists

- **Learning‑first**: Understand dataset prep, fine‑tuning, and inference—not just a one‑click app.
- **Privacy‑first**: Reference audio and generated speech stay local. No cloud uploads.
- **Ritual with intent**: Writing and updating your eulogy can be a reflective practice; this lets you speak it yourself, on your terms.

---

## Features

- **Interactive dataset prep**: splits raw audio into clean 1.5–12s chunks, peak‑normalizes, writes XTTS/LJS metadata.
- **Windows/Linux/macOS friendly**: no hardcoded user paths; uses CLI args and environment variables.
- **XTTS v2 fine‑tune**: converts metadata to LJS 3‑column format, sets reasonable clip/text limits, and patches PyTorch’s `weights_only` change for compatibility.
- **Stable inference**: finds latest checkpoint, robustly loads references, and defaults to **stable** conditioning (no randomization).
- **New: Gradio UI**: one‑file **local** web app for interactive inference—no front‑end code or cloud needed.

---

## Repo Layout

```
.
├─ README.md
├─ gradio_app.py                 # NEW: Local web UI (Gradio)
└─ scripts/
   ├─ prepare_dataset.py         # Build dataset + metadata
   ├─ finetune_xtts.py           # Fine‑tune XTTS v2 locally
   └─ infer_xtts.py              # CLI inference utilities
```

---

## Quickstart

### 0) Environment

```bash
# Python 3.10+ recommended
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install TTS==0.22.0 torch torchaudio librosa soundfile numpy gradio
```

> If NumPy/torch wheels mismatch, reinstall compatible wheels for your OS and (optionally) CUDA.

### 1) Prepare data

Place your source audio (wav/mp3/flac/m4a/ogg) under a folder, e.g. `./raw_audio/`.

```bash
python scripts/prepare_dataset.py \
  --input ./raw_audio \
  --output ./my_voice_model \
  --speaker target_speaker \
  --language en \
  --target-len 12 --max-len 12 --top-db 30 --gap-merge 0.30 --min-chunk 1.5
```

This writes:
- WAV chunks → `./my_voice_model/dataset/wavs/`
- XTTS‑ready CSVs → `./my_voice_model/dataset/metadata.csv` and `metadata_ljs.csv`

### 2) Fine‑tune

Download **XTTS v2** pretrained files (e.g., `model.pth`) into `./pretrained/` (or anywhere—configurable).

```bash
python scripts/finetune_xtts.py \
  --dataset-dir ./my_voice_model/dataset \
  --pretrained-dir ./pretrained \
  --output-root ./runs \
  --aux-cache-dir ./cache \
  --language en \
  --batch-size 1 \
  --grad-accum-steps 8 \
  --learning-rate 5e-6 \
  --save-step 10000
```

Outputs a new run directory under `./runs/xtts_gpt_ft_YYYYMMDD_HHMMSS` with checkpoints and logs.

### 3) Inference (CLI)

```bash
python scripts/infer_xtts.py \
  --run-dir ./runs/xtts_gpt_ft_YYYYMMDD_HHMMSS \
  --text "This is my updated eulogy paragraph for October." \
  --speaker-wav ./my_voice_model/dataset/wavs/sample_000.wav \
  --out-path ./out.wav \
  --language en \
  --cond-len 8.0 \
  --temperature 0.5 --length-scale 1.0 --repetition-penalty 10.0
```

### 4) Inference (NEW: Gradio UI)

Run a **local web app** at `http://127.0.0.1:7860`—no uploads, local only:

```bash
python gradio_app.py
```

- **Run directory**: paste path like `./runs/xtts_gpt_ft_YYYYMMDD_HHMMSS` (must contain `config.json` & checkpoints).
- **Vocab**: if `vocab.json` isn’t found automatically, specify a local path (e.g., `./cache/vocab.json`).
- **Reference audio**: upload or record a short clean clip of your voice (no music).
- Click **1) Load/Reload Model**, then **2) Generate**.

Output is saved under `./out/tts_out.wav` and also playable in the browser.

---

## Configuration via Environment Variables (optional)

All CLI flags also read from env vars:

- `DATASET_DIR`, `PRETRAINED_DIR`, `OUTPUT_ROOT`, `AUX_CACHE_DIR`, `LANGUAGE`

---

## Tips

- Keep reference audio **clean** (no music), 8–15s total is enough to start.
- Training clips between **1.5–12s** are the most stable.
- For a bi‑annual eulogy refresh: keep a dated text file; re‑fine‑tune occasionally with fresh clean audio of your natural voice.

---

## Troubleshooting

- **NumPy 2.x vs compiled deps**: If you see “A module compiled for NumPy 1.x…”, downgrade numpy (`pip install "numpy<2"`) or upgrade affected libraries to NumPy‑2‑compatible builds.
- **PyTorch 2.6 `weights_only`**: Scripts patch Coqui’s `load_fsspec` to set `weights_only=False` for compatibility.
- **Missing aux files**: If `dvae.pth`, `mel_stats.pth`, or `vocab.json` are missing, the trainers will attempt to download to `./cache/`. Offline? Place files manually there.

---

## Roadmap

- Simple batch generator that reads a dated `.txt` and renders audio with your latest run.
- Add VAD and loudness normalization options during prep.
- Optional diarization to filter non‑target speakers.
- GPU/CPU auto‑config with mixed‑precision on supported GPUs.

---

## License

MIT. Use responsibly. Cloned voices can cause harm if misused.
