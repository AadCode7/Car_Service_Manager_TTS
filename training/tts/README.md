# Indian-English TTS: pretrained baseline and fine-tuning plan

This directory adds a separate TTS track without changing the existing ASR implementation.

## Model selected

The initial voice is **AI4Bharat Indic-TTS English**, using its FastPitch acoustic model and HiFi-GAN vocoder. The official model documentation identifies English as Indian-accent English and lists both male and female speakers. We will start with the male speaker.

- Official repository: https://github.com/AI4Bharat/Indic-TTS
- Official inference instructions: https://github.com/AI4Bharat/Indic-TTS/tree/master/inference
- Official English checkpoint: https://github.com/AI4Bharat/Indic-TTS/releases/download/v1-checkpoints-release/en.zip
- The English archive is approximately 1.53 GB.
- Expected output sample rate: 22,050 Hz.
- The weights are downloaded at runtime and must not be committed to Git.

This is a pretrained Indian-English voice, not a clone of a particular person. The initial target is clear, warm, moderately deep, conversational and professional.

**Licensing gate:** review the current repository, checkpoint and underlying training-data terms before any commercial deployment or redistribution. A code repository licence should not be assumed to grant unrestricted commercial rights to every model checkpoint or dataset.

## Stage 1: run pretrained inference in Kaggle

Use a Kaggle notebook with Internet enabled and a GPU accelerator (Tesla T4 is sufficient for this initial inference test). Clone the project:

```python
%cd /kaggle/working
!git clone https://github.com/AadCode7/Car_Service_Manager_TTS.git
%cd /kaggle/working/Car_Service_Manager_TTS
```

Check the runtime before installing anything. Do not upgrade the notebook's CUDA-enabled PyTorch blindly:

```python
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

Check the Python version before installing. The upstream inference requirements contain legacy pins (including `numba==0.56.2`) that are not compatible with every modern Python runtime. Use a Python 3.9 or 3.10 environment for this legacy stack; do not try to force those pins into a Python 3.11/3.12 notebook kernel.

```python
import sys, torch
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
```

If the runtime is Python 3.11 or newer, stop here and use a compatible Python 3.9/3.10 GPU environment before continuing. Do not downgrade or replace the notebook's CUDA-enabled PyTorch in-place. This compatibility gate is intentional: the official inference stack is older than the current Kaggle runtime in some notebook images.

In a compatible Python 3.9/3.10 environment, install the official inference dependencies:

```python
%cd /kaggle/working
!git clone --depth 1 https://github.com/AI4Bharat/Indic-TTS.git
%cd /kaggle/working/Indic-TTS/inference
!sudo apt-get update -qq
!sudo apt-get install -y -qq libsndfile1-dev ffmpeg enchant
!pip install -r requirements-ml.txt -r requirements-utils.txt
```

After installation, re-check `torch.__version__` and `torch.cuda.is_available()`. If the install changes the active PyTorch version or reports a CUDA incompatibility, stop and rebuild the environment rather than proceeding with a broken torch/CUDA setup.

Download the English checkpoint into the project repository's ignored artifacts directory:

```python
%cd /kaggle/working/Car_Service_Manager_TTS
!python training/tts/download_checkpoint.py \
  --checkpoint-root /kaggle/working/Car_Service_Manager_TTS/artifacts/tts/checkpoints
```

The archive is around 1.53 GB. Allow enough free disk space for both the ZIP and extracted files. The script validates the expected FastPitch and HiFi-GAN files after extraction.

Generate a first sample:

```python
%cd /kaggle/working/Car_Service_Manager_TTS
!python training/tts/synthesize.py \
  --checkpoint-root /kaggle/working/Car_Service_Manager_TTS/artifacts/tts/checkpoints \
  --speaker male \
  --device auto \
  --text "Hello, welcome to the service centre. Your vehicle is scheduled for its regular service this Friday." \
  --output /kaggle/working/Car_Service_Manager_TTS/artifacts/tts/generated/first_sample.wav
```

Listen to the WAV from the Kaggle output panel:

```python
from IPython.display import Audio, display
display(Audio("/kaggle/working/Car_Service_Manager_TTS/artifacts/tts/generated/first_sample.wav"))
```

Then synthesize the fixed prompt set in `evaluation_prompts.txt`. Pay particular attention to Indian names, registration numbers, vehicle brands/models, mileage, PSI, dates, rupee amounts and abbreviations. Keep the exact text and compare the same prompts for every checkpoint.

## Stage 2: evaluate before fine-tuning

Record a baseline judgement for:
- Pronunciation and intelligibility.
- Naturalness, prosody and sentence rhythm.
- Indian-English accent suitability.
- Digits, dates, currency, units and automotive terminology.
- Audio artefacts, pauses and clipping.
- Generation time and real-time factor.

Do not fine-tune simply because a pretrained model exists. First establish whether the baseline already meets the voice requirement and identify specific pronunciation or prosody failures.

## Stage 3: transfer learning (requires a suitable dataset)

The upstream Indic-TTS training code supports partial initialisation through `--pretrained_checkpoint_path`. Its English training formatter expects a dataset directory containing:
- `wavs-22k/<audio-id>.wav`
- `metadata_train_male.csv`
- `metadata_test_male.csv`

Each metadata row has this exact pipe-delimited format:

```text
audio_id|verified transcript|male
```

The upstream formatter resolves the WAV path as `wavs-22k/<audio-id>.wav`. The English training entry point can filter to `--speaker male` and initialise compatible layers from the pretrained FastPitch checkpoint. Fine-tuning the acoustic model does not automatically fine-tune the HiFi-GAN vocoder.

**Do not run the upstream training script yet.** We have not selected or validated a licensed/consented Indian-English male speech corpus, confirmed its redistribution/commercial terms, or prepared a speaker/session-disjoint evaluation set. A few short recordings are not enough for a reliable voice adaptation experiment. The first milestone is pretrained inference and listening evaluation.

When a suitable dataset is selected, we will add a dataset validator and a conservative training configuration tied to the exact upstream code revision. The pretrained vocoder will remain frozen initially unless objective listening tests show a vocoder-specific problem.

## Repository layout

- `config.yaml`: model choice, voice target, paths and deferred fine-tuning settings.
- `download_checkpoint.py`: downloads and safely extracts the official English archive.
- `synthesize.py`: loads the English FastPitch + HiFi-GAN checkpoint and writes a WAV.
- `evaluation_prompts.txt`: fixed car-service prompt set for repeatable listening comparisons.

## Important

- Do not commit checkpoint ZIPs, extracted weights, generated customer recordings, or real customer audio.
- Keep this TTS experiment isolated from `training/asr/`.
- The pretrained model is a baseline; it does not meet a from-scratch TTS research objective.
- No TTS inference or fine-tuning run has been validated by this repository change. Run Stage 1 in Kaggle and share the first audio/output before deciding on fine-tuning.
