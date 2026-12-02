"""Analyse pitch/prosody in a generated TTS WAV, optionally against a natural reference.

This is an acoustic diagnostic, not an objective measure of human-likeness.
It uses librosa.pyin to estimate voiced fundamental frequency (F0).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np


def analyse_audio(
    audio_path: Path,
    sample_rate: int,
    fmin: float,
    fmax: float,
    frame_length: int,
    hop_length: int,
) -> dict:
    waveform, sr = librosa.load(
        str(audio_path), sr=sample_rate, mono=True
    )
    if waveform.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    f0, voiced_flag, voiced_prob = librosa.pyin(
        waveform,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    voiced_f0 = f0[voiced_flag & np.isfinite(f0)]
    if voiced_f0.size == 0:
        raise RuntimeError(
            f"No voiced pitch frames detected in {audio_path}. "
            "Check the audio, sample rate and fmin/fmax range."
        )

    semitones = 12.0 * np.log2(voiced_f0 / 1.0)
    metrics = {
        "audio": str(audio_path),
        "duration_seconds": float(len(waveform) / sr),
        "sample_rate": int(sr),
        "voiced_frame_ratio": float(np.mean(voiced_flag)),
        "median_f0_hz": float(np.median(voiced_f0)),
        "f0_p10_hz": float(np.percentile(voiced_f0, 10)),
        "f0_p90_hz": float(np.percentile(voiced_f0, 90)),
        "f0_p10_p90_semitones": float(
            12.0 * np.log2(
                np.percentile(voiced_f0, 90)
                / np.percentile(voiced_f0, 10)
            )
        ),
        "median_voiced_probability": float(
            np.nanmedian(voiced_prob[voiced_flag])
        ),
    }

    return {
        "metrics": metrics,
        "times": times,
        "f0": f0,
        "voiced_flag": voiced_flag,
        "voiced_prob": voiced_prob,
    }


def save_analysis(
    result: dict,
    output_prefix: Path,
    label: str,
) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = output_prefix.with_name(
        output_prefix.name + "_metrics.json"
    )
    csv_path = output_prefix.with_name(
        output_prefix.name + "_pitch.csv"
    )
    plot_path = output_prefix.with_name(
        output_prefix.name + "_pitch.png"
    )

    metrics_path.write_text(
        json.dumps(result["metrics"], indent=2) + "\n",
        encoding="utf-8",
    )

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_seconds", "f0_hz", "voiced", "voiced_probability"])
        for time_s, f0, voiced, probability in zip(
            result["times"],
            result["f0"],
            result["voiced_flag"],
            result["voiced_prob"],
        ):
            writer.writerow([
                f"{time_s:.4f}",
                "" if not np.isfinite(f0) else f"{f0:.3f}",
                bool(voiced),
                "" if not np.isfinite(probability) else f"{probability:.4f}",
            ])

    plt.figure(figsize=(13, 4))
    plt.plot(
        result["times"],
        result["f0"],
        linewidth=1.1,
        label=f"{label} F0",
    )
    plt.xlabel("Time (seconds)")
    plt.ylabel("Fundamental frequency (Hz)")
    plt.title(f"Voiced pitch contour: {label}")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()

    print(f"Metrics: {metrics_path}")
    print(f"Pitch CSV: {csv_path}")
    print(f"Pitch plot: {plot_path}")
    print(json.dumps(result["metrics"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate F0 and pitch variation in TTS audio."
    )
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--reference-audio", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tts/prosody"))
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--fmin", type=float, default=65.0)
    parser.add_argument("--fmax", type=float, default=350.0)
    parser.add_argument("--frame-length", type=int, default=2048)
    parser.add_argument("--hop-length", type=int, default=256)
    args = parser.parse_args()

    for path in [args.audio, args.reference_audio]:
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"Audio file does not exist: {path}")

    generated = analyse_audio(
        args.audio,
        args.sample_rate,
        args.fmin,
        args.fmax,
        args.frame_length,
        args.hop_length,
    )
    save_analysis(generated, args.output_dir / "generated", "Generated TTS")

    if args.reference_audio is not None:
        reference = analyse_audio(
            args.reference_audio,
            args.sample_rate,
            args.fmin,
            args.fmax,
            args.frame_length,
            args.hop_length,
        )
        save_analysis(reference, args.output_dir / "reference", "Natural reference")

        print("\nSide-by-side summary (descriptive only):")
        for key in [
            "median_f0_hz",
            "f0_p10_hz",
            "f0_p90_hz",
            "f0_p10_p90_semitones",
            "voiced_frame_ratio",
        ]:
            print(
                f"{key}: generated={generated['metrics'][key]:.4f}, "
                f"reference={reference['metrics'][key]:.4f}"
            )


if __name__ == "__main__":
    main()
