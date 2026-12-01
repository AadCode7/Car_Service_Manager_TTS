"""Download and safely extract the official AI4Bharat English TTS checkpoint."""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_URL = (
    "https://github.com/AI4Bharat/Indic-TTS/releases/download/"
    "v1-checkpoints-release/en.zip"
)
EXPECTED_FILES = (
    Path("en/fastpitch/best_model.pth"),
    Path("en/fastpitch/config.json"),
    Path("en/fastpitch/speakers.pth"),
    Path("en/hifigan/best_model.pth"),
    Path("en/hifigan/config.json"),
)


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100_000_000:
        print(f"Archive already exists: {destination}")
        return

    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(
        url, headers={"User-Agent": "Car-Service-Manager-TTS/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            total = int(response.headers.get("Content-Length", "0"))
            downloaded = 0
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        percent = 100.0 * downloaded / total
                        print(
                            f"\rDownloaded {downloaded / 1e9:.2f} / "
                            f"{total / 1e9:.2f} GB ({percent:.1f}%)",
                            end="",
                            flush=True,
                        )
        print()
        if temporary.stat().st_size < 100_000_000:
            raise RuntimeError(
                "Downloaded archive is unexpectedly small. Check Kaggle internet access."
            )
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        root = destination.resolve()
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe path in checkpoint archive: {member.filename}")
        zipped.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url", default=DEFAULT_URL, help="Official AI4Bharat English checkpoint URL"
    )
    parser.add_argument(
        "--checkpoint-root",
        default="artifacts/tts/checkpoints",
        help="Directory in which the archive is extracted",
    )
    parser.add_argument(
        "--archive",
        default=None,
        help="Optional archive path; defaults to <checkpoint-root>/en.zip",
    )
    args = parser.parse_args()

    checkpoint_root = Path(args.checkpoint_root).expanduser().resolve()
    archive = (
        Path(args.archive).expanduser().resolve()
        if args.archive
        else checkpoint_root / "en.zip"
    )

    if all((checkpoint_root / item).is_file() for item in EXPECTED_FILES):
        print(f"English TTS checkpoint is already present: {checkpoint_root}")
        return

    # Accept archives that place fastpitch/ and hifigan/ directly at the root.
    flat_layout = all((checkpoint_root / item.relative_to("en")).is_file() for item in EXPECTED_FILES)
    if flat_layout:
        english_dir = checkpoint_root / "en"
        english_dir.mkdir(parents=True, exist_ok=True)
        for name in ("fastpitch", "hifigan"):
            source = checkpoint_root / name
            target = english_dir / name
            if source.is_dir() and not target.exists():
                source.rename(target)
        if all((checkpoint_root / item).is_file() for item in EXPECTED_FILES):
            print(f"English TTS checkpoint is ready: {checkpoint_root}")
            return

    print("Downloading the official AI4Bharat Indian-English checkpoint.")
    print("The archive is approximately 1.5 GB; keep enough Kaggle disk space free.")
    download(args.url, archive)

    print(f"Extracting to: {checkpoint_root}")
    safe_extract(archive, checkpoint_root)

    # Normalise archives that contain fastpitch/ and hifigan/ without an en/ prefix.
    english_dir = checkpoint_root / "en"
    if not english_dir.exists() and (checkpoint_root / "fastpitch").is_dir():
        english_dir.mkdir(parents=True, exist_ok=True)
        for name in ("fastpitch", "hifigan"):
            source = checkpoint_root / name
            target = english_dir / name
            if source.is_dir() and not target.exists():
                source.rename(target)

    missing = [str(item) for item in EXPECTED_FILES if not (checkpoint_root / item).is_file()]
    if missing:
        raise RuntimeError(
            "The archive did not contain the expected model files. "
            f"Missing: {', '.join(missing)}. Inspect the extracted directory before continuing."
        )

    print("Checkpoint validation passed.")
    for item in EXPECTED_FILES:
        path = checkpoint_root / item
        print(f"  {item}: {path.stat().st_size / (1024 * 1024):.1f} MB")
    print("Keep these model weights outside Git; the repository ignores artifacts/.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
