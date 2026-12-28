ORIGINAL WHISPER RETRAINING GUIDE (historical)
These instructions preserve the controlled training experiments and local Windows paths.
They do not describe the original Punglish Small checkpoint ultimately deployed.
See README.md and ../05_System_Integration/README.md for final deployment.

REFINED WHISPER ASR | Punjabi/Punglish (Roman script)
===================================================
A new fine-tuning run from openai/whisper-small, NOT an old project checkpoint.
This document covers speech-to-text only. The final text translation module is
in ../03_Text_Translation/.

1. SETUP (Windows PowerShell)
Extract ZIP into C:\whisper_test\whisper_refined\ (a separate folder).
Open your existing CUDA Python virtual environment and run:
  cd C:\whisper_test\whisper_refined
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
  python -m pip install -r requirements_whisper.txt
  python -c "import torch,transformers; print(torch.cuda.is_available(), transformers.__version__)"
The requirements target Transformers 4.57.x; keep existing CUDA PyTorch.
Installing requirements can change package versions; if you need to protect another
project environment, create a separate environment with matching CUDA PyTorch.

2. DATASET (existing files, no need to recreate)
C:\Dataset\train.csv              audio,text (394 unique recordings)
C:\Dataset\test.csv               audio,text (154 unique recordings)
C:\Dataset\ns_train.csv           noisy_audio,clean_audio
C:\Dataset\ns_test.csv            noisy_audio,clean_audio
C:\whisper_test\cnn_combined_half\train_split.csv
C:\whisper_test\cnn_combined_half\validation_split.csv
C:\whisper_test\cnn_combined_half\pi_deploy\cnn_fp32.onnx
C:\whisper_test\cnn_combined_half\pi_deploy\deploy_config.json
The actual uploaded Whisper CSVs and previously uploaded CNN split manifests match.
The code checks paths on your computer, never assumes the audio is present.
The original train/test split is 394/154; reuse the CNN fit/validation groups
(355/39) to avoid training Whisper/CNN on the same recordings as ASR validation.
This is recording-level, not speaker-level separation. No speaker IDs supplied.
Default: one fixed noisy variant per original, plus its CNN-denoised version and
clean original; train 1065 and validate 117 examples if all files are present.
Use --noise-per-clean 0 for all six noisy variants (more data and much longer).
Use --clean-only for a separate clean experiment, or --no-cnn for clean+noisy.
The half-width FP32 model is the fixed CNN candidate in this experiment.
It was retained in the completed prototype after live listening comparisons.
The bundled pi_infer.py is the same CNN preprocessing implementation used before.
CSV paths are resolved locally; default paths assume Windows. Override CLI paths
if needed. If moving datasets to Linux, replace Windows absolute CSV paths with
valid relative or Linux paths first. No waveform longer than 30 s is accepted.

3. DRY RUN
  python train_whisper_refined.py --dry-run
Checks paths, transcripts, CNN split alignment, selected audio metadata, and
separation. No model download/training. It does not decode every audio file.

4. SMALL GPU TRIAL (8 train + 4 val originals, 1 epoch)
  python train_whisper_refined.py --smoke
Saves C:\whisper_test\whisper_refined_trial\, no test inference. This is a
technical check, not a meaningful quality evaluation. Full training starts fresh.
If a trial folder already exists, choose a different --out-dir.

5. FULL TRAINING (after trial works)
  python train_whisper_refined.py
10 epochs maximum, early stopping patience 3, lr 1e-5, batch 1, accumulation 4,
AdamW, gradient checkpointing, mixed precision (BF16 when supported, otherwise FP16).
Uses disk-cached preprocessed features. Allow several GB for features/checkpoints;
prefer at least 15 GB free. Actual memory and speed depend on hardware.
Validation uses equal examples for clean/noisy/denoised with default settings;
selects lowest pooled corpus WER, not test performance. WER/CER are percentages,
can exceed 100%, and are normalized for case, spaces, punctuation only (no
Roman spelling equivalence). Sentence accuracy is exact normalized match.
If CUDA OOM occurs, send error first. Batch already 1; try --freeze-encoder
in a NEW output directory or smaller --base-model openai/whisper-base only if needed.
If interrupted AFTER a saved checkpoint, repeat same command with --resume;
all original settings and data must match. This is not for extending epochs.

6. OUTPUT (C:\whisper_test\whisper_refined_small\)
  best_model/                   HF model, generation config and processor
  checkpoint-*/                 resumable training states (limited retention)
  train_manifest.csv, validation_manifest.csv, test_manifest.csv
  run_config.json, trainer_history.json, epoch_metrics.csv
  loss_graph.png, wer_graph.png, cer_graph.png, accuracy_graph.png
  validation_predictions.csv, validation_metrics.json
  features/                     disk cache, may be deleted after training if needed
Training loss is approximate logged-step epoch average. WER/CER/accuracy graphs
are validation-only; no expensive full-training generation each epoch.

7. TEST ONLY AFTER CHOOSING THE MODEL USING VALIDATION
  python evaluate_whisper.py --noise-per-clean 1
For all 924 noisy test versions and corresponding CNN results:
  python evaluate_whisper.py --out-dir C:\whisper_test\whisper_refined_evaluation_all
Default evaluation uses full 154 clean and all 924 noisy + 924 denoised examples
(2002 total). The shorter first command uses 462 total, unless variant counts
change. Avoid tuning on test results. The original test was used in older scripts,
so collect fresh unseen recordings for final research claims.
Outputs: summary.csv/json, predictions.csv, by_noise_level.csv, by_noise_type.csv,
by_source.csv. Compare paired noisy and denoised corpus WER and CER.
A separate pretrained baseline can be evaluated on the same fixed test selection
with --model openai/whisper-small --out-dir C:\whisper_test\whisper_base_eval;
stock Punjabi Whisper may output Gurmukhi, so Roman-script exact-match metrics
penalize script mismatch as well as recognition errors.

8. SINGLE RECORDING
  python transcribe_whisper.py C:\whisper_test\noisy4.wav
  python transcribe_whisper.py C:\whisper_test\noisy4.wav --cnn-model C:\whisper_test\cnn_combined_half\pi_deploy\cnn_fp32.onnx
Short clips up to 30 seconds. Output is Roman Punjabi/Punglish text.

9. RASPBERRY PI (original planning notes)
The saved Hugging Face model is a reference checkpoint; Whisper Small is far larger
than the CNN. Benchmark optimized CPU inference (e.g. CTranslate2 int8) separately
and compare WER/latency before selecting the deployment model. These original training scripts do not automatically export models for Pi deployment.
See ../05_System_Integration/ for the integrated prototype and recorded latency.
