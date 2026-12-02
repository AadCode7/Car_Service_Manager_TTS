# Project Progress

**Project:** Car Service Manager with Voice Agent  
**Repository:** https://github.com/AadCode7/Car_Service_Manager_TTS  
**Working branch:** `main`  
**Last updated:** 2026-12-02

## Project objective and confirmed constraints

Build a local employee-facing car service management application with a voice agent. The application frontend/backend/database run locally. Speech-model training and inference use remote GPU resources because the laptop's GTX 1650 is not the target for model training or inference.

The main research objective is to build our own English speech recognition (ASR) and speech synthesis (TTS) models with weights trained from random initialisation. Pretrained speech checkpoints and fine-tuning a pretrained model do not satisfy the main objective. Groq is reserved for conversational LLM reasoning, not ASR/TTS.

The application reads accurate customer, vehicle and service records held by the company. The user supplies optimal/reference vehicle values. AI-generated customer-request details are editable drafts and require supervisor approval before official records/work orders change. Payment scope is estimates and payment breakdowns only, with no payment gateway or transactions. Voice interaction is a browser/laptop microphone and speaker simulation; Vapi is optional for comparison, not a core dependency.

## Current repository state

- [x] Confirmed repository exists and default branch is `main`.
- [x] Created `architecture.md` and `progress.md`.
- [x] Added a root `README.md` with the project landing page and Kaggle/Colab quick start.
- [x] Added a `.gitignore` for datasets, recordings, model weights, tokenizers, artifacts, secrets and runtime files.
- [x] Added the ASR training package under `training/asr/`.
- [x] Added a notebook-specific ASR README with Kaggle/Colab instructions.
- [x] Python syntax compilation passed in GitHub Actions.
- [x] Run the original randomly initialised Conformer experiment; it made negligible recognition progress and is retained as the from-scratch baseline.
- [x] Add a separate wav2vec2 transfer-learning baseline and evaluate it on LibriSpeech-derived held-out data.
- [x] Add automotive recording guidance, prompt bank, metadata template, manifest validation and a conservative adaptation config.
- [ ] Automotive-domain data collection and adaptation are deferred because no suitable recording sources are currently available. Do not block general ASR research on this.
- [ ] Keep the from-scratch ASR research track separate; do not present the pretrained transfer model as the final model trained from random initialisation.

## Technology and model decisions

| Area | Decision | Status |
|---|---|---|
| Frontend/backend/database | Local React + TypeScript, FastAPI, SQLite | Planned |
| Conversation LLM | Groq API behind a backend adapter | Planned |
| ASR research baseline | Random-initialised English FastConformer-inspired Conformer-CTC | Implemented; initial training showed negligible recognition progress |
| ASR feature frontend | 16 kHz, 80 log-Mel features, per-utterance CMVN | Implemented for the from-scratch Conformer path |
| Tokenizer | SentencePiece unigram/BPE; ID 0 reserved for CTC blank | Implemented for Conformer; separate 39-symbol character tokenizer for wav2vec2 |
| Encoder | 8x depthwise-separable convolutional subsampling; 9-frame Conformer kernels; Macaron FFNs; rotary self-attention; GLU/depthwise convolution; PyTorch SDPA | Implemented |
| Training | CTC loss, SpecAugment, speed perturbation, duration buckets, AdamW, warmup/cosine schedule, AMP, gradient clipping, EMA | Implemented |
| Evaluation | Validation/test loss, corpus WER/CER, utterance predictions and optional CTC prefix beam search | Implemented for both paths; automotive slot exact-match evaluation remains to be added |
| Charts | Loss, WER/CER, learning rate, epoch time, per-utterance WER distribution and WER vs duration | Implemented |
| Model storage | Best checkpoint, last/resume checkpoint, tokenizer and model/audio config | Implemented |
| Temporary inference | API-key-protected FastAPI endpoint; can be exposed through a temporary tunnel | Implemented in the original ASR path; end-to-end automotive deployment not validated |
| TTS | AI4Bharat Indic-TTS English: pretrained FastPitch + HiFi-GAN, male speaker | Checkpoint loading and WAV generation validated on Kaggle; subjective prosody quality is below target |
| Vapi | Optional browser-based comparison | Optional |

### Research positioning

The current code is a **research-informed FastConformer-inspired Conformer-CTC baseline**, not a faithful Zipformer/FastConformer reproduction and not a claim of state-of-the-art benchmark performance. It uses recent, practical techniques in a compact implementation suitable for an initial free-notebook experiment. The architecture roadmap documents a Zipformer-style multi-resolution encoder and RNN-T as later research upgrades.

Training from random initialisation is materially harder than using a large pretrained speech foundation model. The initial LibriSpeech read-speech corpus is a baseline; automotive domain accuracy needs additional permissioned English speech and human-corrected transcripts.

## Current measured ASR results and interpretation

### From-scratch Conformer-CTC
- The original randomly initialised Conformer-CTC implementation remains in the repository.
- The initial experiment produced near-random recognition (WER/CER approximately 0.98), with the CTC output dominated by blank predictions.
- This is a failed baseline, not a completed model milestone. Do not spend more time repeating the same training recipe without a concrete architecture/data/optimisation change and a short diagnostic experiment.

### Wav2Vec2 transfer-learning benchmark
- Added a separate torchaudio Wav2Vec2-base CTC path with a 39-symbol character vocabulary (letters, apostrophe, spaces and digits).
- The held-out LibriSpeech-derived evaluation reported greedy WER 11.79% / CER 4.93%; beam width 10 reported WER 11.56% / CER 4.70%.
- These are read-speech development results, not automotive-domain results. The wav2vec2 encoder was pretrained on LibriSpeech audio, so a split derived from train-clean-100 is not a fully independent acoustic test.
- This path is useful as a practical reference and an automotive adaptation experiment. It does **not** satisfy the documented final requirement that our own ASR/TTS weights be trained from random initialisation. Keep the two research tracks clearly labelled.

### Automotive adaptation preparation (deferred)
- Added `training/asr/prepare_automotive.py`, `training/asr/automotive_config.yaml`, recording prompts, metadata template and collection instructions.
- The manifest builder requires explicit speaker consent and human-verified transcripts, validates audio files and writes speaker-disjoint train/valid/test JSONL manifests.
- The adaptation path initialises from `artifacts/asr-transfer/best.pt` and writes separately to `artifacts/asr-automotive`; it does not overwrite the Conformer or transfer baseline.
- The automotive manifest builder and CUDA smoke test have **not yet been run against a real automotive recording collection**. No automotive WER or slot-accuracy claim is available. This work is intentionally parked until suitable licensed/consented recordings become available; it is not the current blocker for the general ASR research track.
- The complete `artifacts/asr-transfer` experiment backup was committed to GitHub in commit `abfe57a04664bde1d5445e8c423f048d31321b3b`. Large model files are managed with Git LFS; confirm the LFS objects are retrievable before treating GitHub as the only durable backup.

## ASR files committed

- `training/asr/config.yaml` — audio, model, optimisation and augmentation configuration.
- `training/asr/requirements.txt` — Python dependencies.
- `training/asr/prepare_librispeech.py` — download/extract LibriSpeech and write JSONL manifests.
- `training/asr/tokenizer.py` — text normalisation and SentencePiece wrapper.
- `training/asr/train_tokenizer.py` — train vocabulary from training transcripts only.
- `training/asr/data.py` — audio loading, resampling, log-Mel features, duration bucketing, collate and SpecAugment.
- `training/asr/model.py` — random-initialised FastConformer-inspired Conformer-CTC network.
- `training/asr/metrics.py` — greedy decoding, CTC prefix beam decoding, WER and CER.
- `training/asr/train.py` — mixed-precision training, validation, EMA, scheduler, periodic mid-epoch checkpoint and resume.
- `training/asr/evaluate.py` — held-out evaluation, test metrics and per-utterance CSV.
- `training/asr/plot_metrics.py` — training and test charts.
- `training/asr/inference.py` — load checkpoint and transcribe audio arrays.
- `training/asr/server.py` — temporary authenticated FastAPI inference service.
- `training/asr/smoke_test.py` — no-download forward/loss/backward smoke test.
- `training/asr/README.md` — Kaggle/Colab setup, commands and Cloudflare Tunnel instructions.

## How to run the first experiment

Run from the repository root in Kaggle or Colab with GPU enabled:

1. Install `training/asr/requirements.txt` after checking the notebook's CUDA-enabled PyTorch installation.
2. Prepare `train-clean-100`, `dev-clean` and `test-clean` manifests with `python -m training.asr.prepare_librispeech`.
3. Train SentencePiece from the training manifest with `python -m training.asr.train_tokenizer`.
4. Run `python -m training.asr.smoke_test`.
5. Run a small real-data check with `python -m training.asr.train --smoke`.
6. Run full training with `python -m training.asr.train`.
7. Evaluate with `python -m training.asr.evaluate`, then create charts with `python -m training.asr.plot_metrics`.
8. Start `python -m training.asr.server` with `ASR_API_KEY` and optionally expose it using the temporary Cloudflare Tunnel documented in the ASR README.

## Progress log

### 2026-12-01 — Automotive adaptation deferred; scratch ASR diagnostics added

- Parked automotive-domain data collection and adaptation because no usable licensed/consented recording source is currently available. This is a deferred enhancement, not a blocker for the general English ASR research track.
- Added `training/asr/diagnose_conformer.py`, a read-only diagnostic that reports CTC alignment feasibility after subsampling, target/output ratios, per-example CTC losses, blank prediction/posterior statistics, greedy examples and gradient norms for the subsampler, Conformer stack and classifier.
- Added `training/asr/conformer_diagnostic_config.yaml` to explicitly select the random-initialised Conformer path and isolate its output directory from the Wav2Vec2 transfer artifacts.
- The diagnostic has been added to GitHub but has **not yet been executed in Kaggle**. No root cause for the earlier blank-output collapse is claimed yet.
- Next action: run the diagnostic on the existing LibriSpeech manifest, share its output, then design a tiny fixed-subset overfit experiment. Do not launch another long training run or change the architecture before reviewing the diagnostic evidence.


### 2026-12-01 — Transfer benchmark and automotive adaptation preparation

- Added a separate Wav2Vec2-base transfer-learning baseline and evaluated it on LibriSpeech-derived held-out data (greedy WER 11.79%, CER 4.93%; beam-10 WER 11.56%, CER 4.70%). These results are read-speech development metrics, not automotive performance or a fully independent acoustic benchmark.
- Added automotive speech collection documentation, a 45-prompt recording bank, a metadata template, a manifest validation/splitting script and a conservative transfer-adaptation config.
- Added checkpoint initialisation to the transfer trainer so automotive adaptation can start from the LibriSpeech transfer checkpoint without overwriting the baseline or resuming its optimiser state.
- Backed up the complete `artifacts/asr-transfer` directory to GitHub using Git LFS (commit `abfe57a04664bde1d5445e8c423f048d31321b3b`).
- No automotive recordings have yet been validated and no automotive adaptation run has been completed. The next critical milestone is collecting a small, consented, human-transcribed Indian-English automotive pilot and validating the speaker-disjoint manifests.
- Reconciled the project status: the Wav2Vec2 path is a transfer-learning reference/benchmark only. The documented final research requirement remains a separately trained, random-initialised ASR and TTS model. The initial random-init Conformer result remains a failed baseline requiring diagnosis, not a completed objective.


### 2026-11-21 — ASR-from-scratch implementation added

- Added a LibriSpeech downloader/extractor and manifest generator for train-clean-100, dev-clean and test-clean.
- Added SentencePiece tokenizer training from training transcripts only, reserving token ID 0 for the CTC blank symbol.
- Added 16 kHz mono loading, resampling, 80-bin log-Mel extraction, per-utterance normalisation, speed perturbation, duration-bucketed batches and SpecAugment.
- Added a random-initialised Conformer-CTC encoder using FastConformer-inspired 8x depthwise-separable subsampling, 9-frame convolution kernels, Macaron feed-forward blocks, rotary attention and PyTorch scaled-dot-product attention.
- Added configurable mid-epoch checkpoints and resume from the next saved batch to reduce lost work when free notebook sessions disconnect.
- Added CTC training with AdamW, warmup/cosine schedule, mixed precision, gradient clipping, EMA, best/last checkpoints and resume support.
- Added validation loss, WER/CER, held-out predictions, optional prefix beam decoding and charts.
- Added single-audio inference plus API-key-protected FastAPI endpoint for temporary remote hosting in a notebook runtime.
- Added notebook setup/instructions and ignored local datasets, recordings, checkpoints, tokenizers and experiment artifacts in Git.
- CI syntax compilation passed. The first CPU smoke-test attempt exposed a missing SentencePiece dependency in the workflow; that dependency has been added, and the rerun is pending. Code has **not yet been trained or benchmarked on a GPU in this session**. The first action is to run the smoke test and short real-data experiment in Kaggle/Colab and fix any runtime issues found.

## Next implementation and validation checklist

### Immediate next milestone: quantify and diagnose TTS prosody

1. Run `training/tts/analyze_prosody.py` on the generated male-speaker WAV in Kaggle.
2. Inspect the F0 contour, voiced-frame ratio, median pitch and 10th-to-90th percentile pitch span.
3. If possible, compare against a clean, naturally spoken Indian-English male reference recording with appropriate permission.
4. Review pitch statistics alongside listening; F0 range alone is not a naturalness metric.
5. Only then decide whether the pretrained checkpoint needs prosody-focused fine-tuning or whether a different pretrained architecture is a better starting point. Do not fine-tune until a suitable licensed/consented corpus and evaluation split are available.

### Deferred: diagnose the from-scratch Conformer CTC collapse

The user chose to move to TTS rather than run the previously prepared Conformer diagnostic. The diagnostic remains in the repository but is not an active task. Resume this research track separately after the initial TTS baseline has been evaluated.

### Deferred: automotive domain adaptation

- [ ] Collect a licensed/consented Indian-English automotive dataset when a viable source becomes available.
- [ ] Validate speaker-disjoint manifests and run the automotive adaptation smoke test.
- [ ] Evaluate critical-field exact match (registration numbers, mileage, PSI, dates and amounts) on a held-out speaker split.

### Later: product application and TTS integration
- [ ] Build company-data import and local relational database.
- [ ] Add user-supplied reference value management and deterministic above/below/within comparison.
- [ ] Add customer/vehicle history, service entitlements, appointments and job cards.
- [ ] Add AI-generated structured request form with transcript evidence and supervisor approval.
- [ ] Evaluate the AI4Bharat Indian-English male pretrained TTS baseline in Kaggle.
- [ ] Select and validate a licensed/consented Indian-English male TTS dataset before transfer fine-tuning.
- [ ] Keep the from-scratch TTS research objective separate from the pretrained transfer-learning baseline.
- [ ] Integrate the custom ASR/TTS endpoints with the local voice console.
- [ ] Compare our own voice pipeline with Vapi on matched test conversations.

## Risks and guardrails

- Free notebook GPU runtimes are limited and can disconnect. Save checkpoints to durable storage during training.
- The 100-hour LibriSpeech download requires several gigabytes of storage. More data and longer training will likely be needed for strong generalisation.
- Read audiobook speech is not representative of automotive conversations. Do not claim domain accuracy from LibriSpeech WER alone.
- WER/CER do not directly measure critical slot correctness. Add exact-match tests for registration numbers, vehicle/model names, dates, mileage, amounts and appointment times.
- The first model is a compact FastConformer-inspired Conformer-CTC baseline. A faithful Zipformer/RNN-T reproduction is a subsequent research milestone.
- Temporary inference tunnels are publicly reachable. Protect the endpoint with a strong API key, keep it out of frontend code, and never upload customer audio without permission.
- Model checkpoints, tokenizer, data, recordings, secrets and output charts stay outside Git unless synthetic/public data and licence rules explicitly permit sharing.
- Keep company vehicle data and user-supplied reference values as the authoritative source. The LLM must not invent reference limits or approve its own customer-request forms.

## Working rules for future changes

1. Inspect current files before changing them.
2. Preserve existing working code and features.
3. Make changes directly on `main`.
4. Add/update tests for each implemented feature.
5. Update this file after each meaningful milestone.
6. Never commit real customer data, recordings, secrets, model weights or downloaded datasets.
7. Do not mark a task complete unless it has actually been implemented and checked.


### 2026-12-01 — Pretrained Indian-English TTS setup added

- Added a separate `training/tts/` pipeline based on the official AI4Bharat Indic-TTS English checkpoint (FastPitch acoustic model + HiFi-GAN vocoder).
- Selected the pretrained male speaker for the requested Indian-English voice target. This is a pretrained speaker identity, not a custom voice clone.
- Added a checkpoint downloader with archive extraction safety checks and expected-file validation. Model weights remain outside Git in the ignored artifacts directory.
- Added a synthesis CLI that loads the pretrained checkpoints and writes 22.05 kHz WAV output.
- Added a fixed car-service evaluation prompt set covering greetings, vehicle models, registration numbers, mileage, PSI, dates, rupee amounts, and service requests.
- Added Kaggle setup, dependency guidance, listening evaluation criteria, checkpoint/licensing cautions, and the upstream fine-tuning dataset format in `training/tts/README.md`.
- Fine-tuning is intentionally deferred until a suitable licensed/consented Indian-English male dataset and speaker/session-disjoint evaluation split are available. The upstream training script is not launched by this change.
- No model download, inference, audio-quality evaluation, or fine-tuning has been run in this commit. The next step is to execute Stage 1 in Kaggle and review the generated WAV before proceeding.


### 2026-12-02 — Pretrained TTS inference validated; prosody issue identified

- Downloaded and verified the official AI4Bharat Indic-TTS English checkpoint in Kaggle. Required FastPitch and HiFi-GAN checkpoint files were present.
- Successfully loaded the pretrained English FastPitch + HiFi-GAN model on a Tesla T4 and generated a 22.05 kHz WAV using the male speaker. The first test sentence generated 6.6 seconds of audio.
- The validated Kaggle runtime was Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Coqui TTS 0.27.4 and Transformers 4.57.6. The Coqui Synthesizer import and model load succeeded after pinning Transformers to 4.57.6. Do not reinstall the upstream legacy requirements or change the working PyTorch/CUDA stack blindly.
- User listening feedback: speech is too slow and sounds robotic, with flat/monotonous pitch and little emphasis. This is a subjective listening assessment, not an objective benchmark.
- Inspected the loaded `ForwardTTS` model. Its `length_scale` is 1.0, `use_pitch=True`, and `use_energy=False`. Duration scaling can adjust speaking rate but cannot independently supply expressive intonation.
- No fine-tuning has started. No model weights, checkpoint archive, generated audio, or customer recordings were added to Git.
- Next: add a reproducible pitch/prosody analysis step, then decide on a suitable licensed/consented Indian-English male speech corpus and fine-tuning plan. Keep the original checkpoint unchanged as the baseline.


### 2026-12-02 — Pitch/prosody analysis utility added

- Added `training/tts/analyze_prosody.py` to estimate voiced fundamental frequency with librosa pYIN and export JSON metrics, frame-level CSV and a pitch-contour plot.
- Added optional natural-reference analysis so generated and reference speech can be inspected side by side. The comparison is descriptive only; it is not an automated naturalness score.
- Updated the TTS README with Kaggle commands and interpretation cautions.
- The analysis script has been committed but has not yet been executed in the user's Kaggle runtime. No analysis results are claimed.
- Next action: run it against the existing `artifacts/tts/first_male_sample.wav` and share the metrics and plot. A clean, consented natural Indian-English male reference recording would improve the comparison.
