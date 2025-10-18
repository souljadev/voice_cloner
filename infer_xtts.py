#!/usr/bin/env python3
# infer_xtts.py — XTTS v2 inference (stable conditioning, cross-platform)
#
# Sanitization:
# - All paths via CLI/env; no personal directories.
# - Uses local ./cache and ./pretrained by default; override with flags.
# - Keeps randomization OFF by default for voice identity stability.
import argparse
from pathlib import Path
import sys
import shutil
import os
import torch
try:
    import soundfile as sf
    _HAVE_SF = True
except Exception:
    _HAVE_SF = False
    import torchaudio
import librosa
import numpy as np
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts
from TTS.utils import io as tts_io
from TTS.utils.manage import ModelManager

_original_load_fsspec = tts_io.load_fsspec
def _patched_load_fsspec(path, map_location=None, cache=False, **kwargs):
    kwargs["weights_only"] = False
    return _original_load_fsspec(path, map_location=map_location, cache=cache, **kwargs)
tts_io.load_fsspec = _patched_load_fsspec

AUX_CACHE_DIR = Path(os.getenv("AUX_CACHE_DIR", "./cache")).resolve()
PRETRAINED_DIR = Path(os.getenv("PRETRAINED_DIR", "./pretrained")).resolve()
PREP_DIR       = AUX_CACHE_DIR / "ref_prepared"

def pick_checkpoint(run_dir: Path) -> Path:
    best = run_dir / "best_model.pth"
    if best.exists():
        return best
    cands = list(run_dir.glob("checkpoint_*/*.pth")) + list(run_dir.glob("*.pth"))
    if not cands:
        raise FileNotFoundError(f"No checkpoints (*.pth) found under: {run_dir}")
    return max(cands, key=lambda p: p.stat().st_mtime)

def find_or_fetch_vocab(run_dir: Path, user_vocab: str | None) -> Path:
    if user_vocab:
        p = Path(user_vocab)
        if not p.exists():
            raise FileNotFoundError(f"--vocab not found: {p}")
        return p
    for c in [
        run_dir / "vocab.json",
        run_dir.parent / "vocab.json",
        AUX_CACHE_DIR / "vocab.json",
        PRETRAINED_DIR / "vocab.json",
    ]:
        if c.exists():
            return c
    AUX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    url = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/vocab.json"
    print(f"[info] Downloading vocab.json to {AUX_CACHE_DIR} ...")
    ModelManager._download_model_files([url], str(AUX_CACHE_DIR), progress_bar=True)
    vocab = AUX_CACHE_DIR / "vocab.json"
    if not vocab.exists():
        raise FileNotFoundError("Failed to fetch vocab.json automatically.")
    return vocab

def sf_can_open(path: Path) -> bool:
    try:
        _ = sf.info(str(path))
        return True
    except Exception:
        return False

def write_wav_pcm(path: Path, y: np.ndarray, sr: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    if _HAVE_SF:
        sf.write(str(path), y, sr, subtype="PCM_16")
    else:
        t = torch.from_numpy(y).float()
        if t.dim() == 1: t = t.unsqueeze(0)
        torchaudio.save(str(path), t, sr, encoding="PCM_S", bits_per_sample=16)

def prepare_reference_wavs(paths):
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    prepared = []
    for i, p in enumerate(paths, start=1):
        src = Path(p)
        if not src.exists():
            raise FileNotFoundError(f"Reference wav not found: {src}")
        dst = PREP_DIR / f"ref_{i:02d}.wav"
        if _HAVE_SF and sf_can_open(src):
            try:
                shutil.copy2(str(src), str(dst))
                prepared.append(str(dst))
                continue
            except Exception:
                pass
        y, sr = librosa.load(str(src), sr=22050, mono=True)
        if y is None or len(y) == 0 or np.allclose(y, 0):
            raise RuntimeError(f"Failed to decode non-empty audio from {src}")
        write_wav_pcm(dst, y, 22050)
        prepared.append(str(dst))
    return prepared

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="Experiment folder with config.json & checkpoints")
    ap.add_argument("--text", required=True, help="Text to synthesize")
    ap.add_argument("--speaker-wav", required=True, help="Reference wav(s); comma-separated allowed")
    ap.add_argument("--out-path", default="out.wav", help="Output wav path")
    ap.add_argument("--language", default=os.getenv("LANGUAGE","en"), help="Language code")
    ap.add_argument("--device", default=None, choices=["cpu","cuda"], help="Force device")
    ap.add_argument("--vocab", default=None, help="Path to vocab.json (optional)")
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--length-scale", type=float, default=1.0)
    ap.add_argument("--repetition-penalty", type=float, default=10.0)
    ap.add_argument("--cond-len", type=float, default=8.0)
    ap.add_argument("--randomize", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        print(f"[error] config.json not found in {run_dir}", file=sys.stderr)
        sys.exit(1)

    ckpt_file = pick_checkpoint(run_dir)
    ckpt_dir  = ckpt_file.parent
    vocab_path= find_or_fetch_vocab(run_dir, args.vocab)

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] Using checkpoint: {ckpt_file}")
    print(f"[info] Checkpoint dir : {ckpt_dir}")
    print(f"[info] Vocab path     : {vocab_path}")
    print(f"[info] Device         : {device}")

    config = XttsConfig()
    config.load_json(str(cfg_path))
    model = Xtts.init_from_config(config).to(device)

    model.load_checkpoint(
        config,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_path=str(ckpt_file),
        vocab_path=str(vocab_path),
        eval=True,
        use_deepspeed=False,
        strict=False,
    )

    spk_list_raw = [p.strip() for p in args.speaker_wav.split(",") if p.strip()]
    if not spk_list_raw:
        print("[error] Provide at least one --speaker-wav", file=sys.stderr); sys.exit(1)

    refs = prepare_reference_wavs(spk_list_raw)

    out = model.inference(
        text=args.text,
        language=args.language,
        *model.get_conditioning_latents(audio_paths=refs, gpt_cond_len=float(args.cond_len), gpt_cond_randomize=bool(args.randomize)),
        temperature=float(args.temperature),
        length_scale=float(args.length_scale),
        repetition_penalty=float(args.repetition_penalty),
        enable_text_splitting=True,
    )

    sr_default = getattr(getattr(config, "audio", None), "output_sample_rate", 24000)
    if isinstance(out, dict):
        wav = out.get("wav")
        sr = int(out.get("sample_rate", sr_default))
    else:
        wav = out[0]
        sr = sr_default if not (isinstance(out, (list, tuple)) and len(out)>1 and isinstance(out[1], (int,float))) else int(out[1])

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if _HAVE_SF:
        sf.write(str(out_path), wav, sr)
    else:
        t = torch.from_numpy(wav).float()
        if t.dim() == 1: t = t.unsqueeze(0)
        torchaudio.save(str(out_path), t, sr)

    print(f"[done] Wrote {args.out_path} (sr={sr})")

if __name__ == "__main__":
    main()
