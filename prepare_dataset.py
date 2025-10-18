#!/usr/bin/env python3
# prepare_dataset.py — interactive dataset generator for XTTS fine-tuning.
#
# Changes vs original:
# - No personal paths; all inputs provided via CLI flags (with sensible defaults).
# - Cross-platform; avoids OS-specific assumptions.
# - Same behavior: voice-activity split, packing up to ~12s, peak-normalize,
#   write XTTS/LJS metadata to metadata.csv & metadata_ljs.csv.
#
# Usage:
#   python prepare_dataset.py --input ./raw_audio --output ./my_voice_model #       --speaker target_speaker --language en --target-len 12 --max-len 12
from __future__ import annotations
import argparse, re
from pathlib import Path
from typing import List, Tuple
import numpy as np
import librosa
import soundfile as sf

_RX_BAD = re.compile(r"[\r\n|]+")

def clean_text(s: str) -> str:
    s = _RX_BAD.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or "..."

def _merge_intervals(intervals: np.ndarray, sr: int, gap_merge_s: float) -> List[Tuple[int, int]]:
    if len(intervals) == 0:
        return []
    merged: List[Tuple[int, int]] = []
    gap_merge = int(gap_merge_s * sr)
    cur_s, cur_e = intervals[0].tolist()
    for s, e in intervals[1:]:
        if s - cur_e <= gap_merge:
            cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged

def _apply_peak_norm(x: np.ndarray, peak_target: float = 0.95) -> np.ndarray:
    if x.size == 0:
        return x.astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if peak > 0:
        x = (x / peak) * peak_target
    return x.astype(np.float32)

def _slice_long(seg: np.ndarray, max_samples: int) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    i = 0
    n = len(seg)
    while i < n:
        j = min(i + max_samples, n)
        out.append(seg[i:j])
        i = j
    return out

def split_and_pack_voiced(
    y: np.ndarray,
    sr: int,
    *,
    target_len_s: float = 12.0,
    max_len_s: float = 12.0,
    top_db: float = 30.0,
    min_chunk_s: float = 1.5,
    gap_merge_s: float = 0.30,
) -> List[np.ndarray]:
    if y.ndim > 1:
        y = librosa.to_mono(y)

    intervals = librosa.effects.split(y, top_db=top_db)
    intervals = _merge_intervals(intervals, sr, gap_merge_s)

    chunks: List[np.ndarray] = []
    max_samples = int(max_len_s * sr)
    target_samples = int(min(target_len_s, max_len_s) * sr)
    min_samples = int(min_chunk_s * sr)

    buf: List[np.ndarray] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len, chunks
        if buf_len >= min_samples:
            piece = np.concatenate(buf, axis=0) if len(buf) > 1 else buf[0].copy()
            chunks.append(_apply_peak_norm(piece))
        buf = []
        buf_len = 0

    for s, e in intervals:
        seg = y[s:e]
        n = len(seg)

        if n > max_samples:
            if buf_len > 0:
                flush()
            for p in _slice_long(seg, max_samples):
                if len(p) >= min_samples:
                    chunks.append(_apply_peak_norm(p))
            continue

        if buf_len + n <= max_samples:
            buf.append(seg)
            buf_len += n
            if buf_len >= target_samples:
                flush()
        else:
            if buf_len > 0:
                flush()
            buf = [seg]
            buf_len = n

    if buf_len > 0:
        flush()

    return [c.astype(np.float32) for c in chunks if len(c) >= min_samples]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="./raw_audio", help="Folder with raw audio (wav/mp3/flac/m4a/ogg)")
    ap.add_argument("--output", default="./my_voice_model", help="Output folder for dataset + metadata")
    ap.add_argument("--speaker", default="target_speaker")
    ap.add_argument("--language", default="en")
    ap.add_argument("--target-len", type=float, default=12.0)
    ap.add_argument("--max-len", type=float, default=12.0)
    ap.add_argument("--top-db", type=float, default=30.0, help="Higher is more aggressive silence trim")
    ap.add_argument("--gap-merge", type=float, default=0.30, help="Merge gaps shorter than this many seconds")
    ap.add_argument("--min-chunk", type=float, default=1.5)
    args = ap.parse_args()

    input_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    dataset_dir = output_dir / "dataset"
    wavs_dir = dataset_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    exts = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
    audio_files = sorted([p for p in input_dir.rglob("*") if p.suffix.lower() in exts])
    if not audio_files:
        print(f"No supported audio files found in {input_dir}")
        return

    rows: List[str] = []
    sr_target = 22050
    valid = 0
    skipped = 0
    total_sec = 0.0

    for idx, apth in enumerate(audio_files, 1):
        try:
            y, sr = librosa.load(str(apth), sr=sr_target, mono=True)
            dur = len(y) / sr if sr else 0.0
            if dur <= args.max_len:
                chunks = [_apply_peak_norm(y)]
            else:
                chunks = split_and_pack_voiced(
                    y, sr,
                    target_len_s=args.target_len,
                    max_len_s=args.max_len,
                    top_db=args.top_db,
                    min_chunk_s=args.min_chunk,
                    gap_merge_s=args.gap_merge,
                )
            if not chunks:
                skipped += 1
                continue

            stem = apth.stem
            def unique_basename(stem: str, ext: str = ".wav"):
                i = 0
                while True:
                    name = f"{stem}_{i:03d}{ext}"
                    if not (wavs_dir / name).exists():
                        return name
                    i += 1

            for j, c in enumerate(chunks):
                dur_c = len(c) / sr_target
                if dur_c < args.min_chunk or dur_c > (args.max_len + 0.25):
                    continue
                fname = unique_basename(stem)
                out_path = wavs_dir / fname
                sf.write(str(out_path), c, sr_target, subtype="PCM_16")
                text = clean_text(f"Sample {idx}_{j}")
                rows.append(f"wavs/{fname}|{args.speaker}|{args.language}|{text}\n")
                valid += 1
                total_sec += dur_c
        except Exception:
            skipped += 1

    seen = {}
    final_rows = []
    for r in rows:
        key = r.split("|", 1)[0]
        if key not in seen:
            seen[key] = 1
            final_rows.append(r)

    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "metadata.csv").write_text("".join(final_rows), encoding="utf-8")
    (dataset_dir / "metadata_ljs.csv").write_text("".join(final_rows), encoding="utf-8")

    print(f"Valid clips: {valid}")
    print(f"Total minutes: {total_sec/60:.2f}")
    print(f"Skipped: {skipped}")
    print(f"Metadata: {dataset_dir/'metadata.csv'}")
    print(f"WAVs dir: {wavs_dir}")

if __name__ == "__main__":
    main()
