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

### Runtime compatibility: validated Kaggle setup

The original upstream `requirements-ml.txt` is a legacy environment specification. Its `numba==0.56.2` pin and legacy `TTS` package do not work in the Python 3.13 Kaggle runtime used for this project. Do **not** install the upstream requirements files unchanged, and do not downgrade or replace the notebook's CUDA-enabled PyTorch in-place.

The following combination has been verified to import Coqui's Synthesizer and load the AI4Bharat English checkpoint in Kaggle:

- Python 3.13.16
- PyTorch 2.11.0+cu130, CUDA 13.0, Tesla T4
- `coqui-tts==0.27.4`
- `transformers==4.57.6`

Transformers 5.x caused an import error because Coqui TTS 0.27.4 expects `isin_mps_friendly`, which was removed from the newer Transformers API. Pinning Transformers to 4.57.6 resolved that import issue in this runtime.

If recreating the environment, inspect the current torch/CUDA versions first and use pip's `--dry-run` before installing anything that could replace PyTorch, NumPy or CUDA-related packages. Do not rerun dependency installation if the validated environment is already working.

The direct checkpoint smoke test has now succeeded in Kaggle. The Synthesizer loaded the English model and generated a WAV at 22.05 kHz. The full upstream Indic-TTS requirements are not needed for this direct FastPitch checkpoint smoke test.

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

## Current validation status (2026-12-02)

The checkpoint download, FastPitch configuration patch, model loading and initial WAV generation have been completed successfully in Kaggle. The tested runtime was Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Coqui TTS 0.27.4 and Transformers 4.57.6.

The first male-speaker sample was 6.6 seconds long. Listening feedback identified slow delivery and flat, monotonous pitch with little emphasis. The checkpoint is therefore a working inference baseline, not yet an acceptable conversational voice.

The loaded model is a `ForwardTTS` model with `use_pitch=True`, `use_energy=False` and `length_scale=1.0`. Changing `length_scale` affects predicted duration/speaking rate; it should not be treated as a fix for expressive intonation. Prosody analysis and a data-backed fine-tuning decision are the next steps. Fine-tuning has not started.

### Step 1: quantify the generated pitch contour

The first listening evaluation identified flat, monotonous pitch and weak emphasis. Run the committed analysis utility against the WAV already generated in Kaggle:

```python
%cd /kaggle/working/Car_Service_Manager_TTS
!python training/tts/analyze_prosody.py \
  --audio artifacts/tts/first_male_sample.wav \
  --output-dir artifacts/tts/prosody
```

If the notebook reports that `librosa` or `matplotlib` is missing, install only the missing package in the active environment. Do not reinstall Coqui TTS or replace PyTorch.

The script writes:
- `generated_metrics.json`: duration, voiced-frame ratio, median F0, F0 10th/90th percentiles and pitch span in semitones.
- `generated_pitch.csv`: frame-level F0 and voicing estimates.
- `generated_pitch.png`: visual pitch contour.

For a meaningful comparison, also provide a short, naturally spoken Indian-English male reference recording (ideally 10–30 seconds, clean speech, no music, licensed/consented for this analysis). Upload it to the Kaggle working directory and run:

```python
!python training/tts/analyze_prosody.py \
  --audio artifacts/tts/first_male_sample.wav \
  --reference-audio /kaggle/working/natural_reference.wav \
  --output-dir artifacts/tts/prosody_comparison
```

The pitch statistics are descriptive, not a naturalness score. Different speakers and sentence content naturally have different F0 ranges. Compare similar sentence types and listen to both recordings; do not force the generated voice to match a reference speaker's exact pitch.

## Stage 2: evaluate before fine-tuning

Record a baseline judgement for:
- Pronunciation and intelligibility.
- Naturalness, prosody and sentence rhythm.
- Indian-English accent suitability.
- Digits, dates, currency, units and automotive terminology.
- Audio artefacts, pauses and clipping.
- Generation time and real-time factor.

Do not fine-tune simply because a pretrained model exists. The initial listening check has already identified a prosody shortfall. Next quantify pitch range and variation, compare against natural Indian-English male reference speech when available, and identify pronunciation failures separately. Keep the original checkpoint unchanged as the baseline.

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
- `analyze_prosody.py`: F0/pitch-contour analysis for generated audio, with optional natural-reference comparison.

## Important

- Do not commit checkpoint ZIPs, extracted weights, generated customer recordings, or real customer audio.
- Keep this TTS experiment isolated from `training/asr/`.
- The pretrained model is a baseline; it does not meet a from-scratch TTS research objective.
- Kaggle inference has been validated; the generated voice still has a prosody/naturalness shortfall. Fine-tuning has not been run.
