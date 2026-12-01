"""Generate one WAV file with the pretrained AI4Bharat Indian-English male voice."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write as write_wav
from TTS.utils.synthesizer import Synthesizer


def load_synthesizer(checkpoint_root: Path, use_cuda: bool) -> Synthesizer:
    english = checkpoint_root / "en"
    fastpitch = english / "fastpitch"
    hifigan = english / "hifigan"

    required = [
        fastpitch / "best_model.pth",
        fastpitch / "config.json",
        fastpitch / "speakers.pth",
        hifigan / "best_model.pth",
        hifigan / "config.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing TTS checkpoint files. Run training/tts/download_checkpoint.py first:\n"
            + "\n".join(missing)
        )

    return Synthesizer(
        tts_checkpoint=str(fastpitch / "best_model.pth"),
        tts_config_path=str(fastpitch / "config.json"),
        tts_speakers_file=str(fastpitch / "speakers.pth"),
        tts_languages_file=None,
        vocoder_checkpoint=str(hifigan / "best_model.pth"),
        vocoder_config=str(hifigan / "config.json"),
        encoder_checkpoint="",
        encoder_config="",
        use_cuda=use_cuda,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--output", default="artifacts/tts/generated/sample.wav")
    parser.add_argument("--checkpoint-root", default="artifacts/tts/checkpoints")
    parser.add_argument("--speaker", choices=["male", "female"], default="male")
    parser.add_argument(
        "--device", choices=["auto", "cuda", "cpu"], default="auto"
    )
    args = parser.parse_args()

    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch must be installed in the active environment.") from error

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    )

    checkpoint_root = Path(args.checkpoint_root).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading AI4Bharat English TTS on {'CUDA' if use_cuda else 'CPU'}...")
    synthesizer = load_synthesizer(checkpoint_root, use_cuda)
    print(f"Synthesizing with the pretrained {args.speaker} speaker...")
    audio = synthesizer.tts(args.text, speaker_name=args.speaker, style_wav="")
    audio = np.asarray(audio)

    if audio.size == 0 or not np.isfinite(audio).all():
        raise RuntimeError("The TTS model returned empty or non-finite audio.")

    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    # AI4Bharat's English FastPitch + HiFi-GAN checkpoint outputs 22.05 kHz audio.
    write_wav(str(output_path), 22050, pcm)
    duration = len(pcm) / 22050
    print(f"Saved: {output_path}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Peak amplitude before PCM conversion: {peak:.4f}")


if __name__ == "__main__":
    main()
