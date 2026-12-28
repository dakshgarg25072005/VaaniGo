ORIGINAL CNN TRAINING GUIDE (historical)
The commands below preserve the original experiment workflow and Windows paths.
For final Raspberry Pi 4 deployment and measured results, see README.md and
../05_System_Integration/README.md. Adjust local paths as needed.

COMBINED RESIDUAL CNN NOISE SUPPRESSION
=======================================

1. Extract these files together in C:\whisper_test (or another folder).
   Keep train_cnn_combined.py and pi_infer.py in the same directory.
   Existing scripts and trained models are not modified.

2. TRAINING ON WINDOWS (VS Code terminal)
   Use your existing PyTorch environment if CUDA already works. Otherwise
   install the CUDA-enabled PyTorch build appropriate for your computer first.
   Install dependencies:
       python -m pip install -r requirements_train.txt
   Check GPU availability:
       python -c "import torch; print(torch.cuda.is_available())"

   Expected default dataset:
       C:\Dataset\ns_train.csv
       C:\Dataset\ns_test.csv
   CSV columns: noisy_audio, clean_audio (or supported aliases).
   Each row is an aligned noisy/clean recording pair. Paths can be absolute
   or relative to --data-root (default C:\Dataset).

   Dry run (checks CSVs, paths, leakage and model size):
       python train_cnn_combined.py --dry-run
   Default full-width model (30 max epochs, early stopping after 5):
       python train_cnn_combined.py
   Lower memory use if CUDA runs out of memory:
       python train_cnn_combined.py --batch-size 1 --cache-mb 256 --out-dir C:\whisper_test\cnn_combined_smallbatch
   For Raspberry Pi comparison, train a separate half-width model:
       python train_cnn_combined.py --width 0.5 --out-dir C:\whisper_test\cnn_combined_half
   Optional: --epochs 15, --workers 2, --skip-export, --skip-int8,
   --calib-method percentile, --onnx-eval-clips 100, --no-amp.
   Cache is disabled when using multiprocessing. Dry run checks path existence,
   not audio decoding. Existing nonempty output directories are protected
   unless --overwrite is supplied. Avoid choosing an old project directory.

3. OUTPUTS (default C:\whisper_test\cnn_combined)
   spectrogram_cnn_v2.pth: best validation checkpoint (width 1 preserves cnn.* keys)
   training_config.json, train_split.csv, validation_split.csv, test_split.csv
   training_history.csv, loss_graph.png
   test_metrics.json, test_clip_metrics.csv, test_by_noise_level_db.csv,
   test_by_source.csv (unknown source if filename/path does not identify it)
   pi_deploy/cnn_fp32.onnx, cnn_int8.onnx (if export/quantization succeeds)
   pi_deploy/deploy_config.json, onnx_validation_metrics.csv
   export_failure.json: present if export or verification fails.
   Do not deploy ONNX files if export verification failed or config is missing.
   INT8 is a candidate only when its mean validation SI-SDR loss is <= 0.3 dB
   and the valid-metric masks match. FP32 remains available. This does not
   guarantee INT8 is faster or better on the Pi.

4. RASPBERRY PI TEST (64-bit OS; final prototype uses Pi 4 Model B)
   Copy pi_infer.py, requirements_pi.txt, deploy_config.json and the ONNX
   model(s) from the same training run into one directory on the Pi.
   Set up an environment:
       python3 -m venv .venv
       source .venv/bin/activate
       python -m pip install -r requirements_pi.txt
   If soundfile needs a system library, install libsndfile1 using apt.
   ONNX Runtime wheel availability depends on the Pi OS/Python version.
   Run on a real recording:
       python pi_infer.py noisy.wav denoised_fp32.wav --model cnn_fp32.onnx
       python pi_infer.py noisy.wav denoised_int8.wav --model cnn_int8.onnx
   With an aligned clean reference:
       python pi_infer.py noisy.wav denoised.wav --model cnn_fp32.onnx --reference clean.wav
   Compare total time, network time, RTF and SNR/SI-SDR. Use the same WAV,
   threads and chunk size for comparison. RTF below 1 means the measured
   denoising computation is faster than the clip duration, not that full
   translation is real time. Microphone, Whisper and translation are excluded.
   Default is 4 CPU threads, 128-frame tiles; --chunk-frames 0 runs whole clip.
   Tiling reduces CNN intermediate memory but is not true streaming; the
   entire waveform and spectrogram are held in memory for global scaling.

5. DESIGN CHOICES AND LIMITS
   16 kHz mono; 4 second training crops; 512 FFT/window, 128 hop.
   Original denoiser normalization: log1p(abs(STFT)) / noisy logmag max.
   Training STFT is PyTorch on GPU if available; Pi uses matching NumPy STFT.
   Periodic Hann, centered constant padding; noisy phase reused for inverse FFT.
   Enhanced normalized spectrum clipped to [0,1] at inference. Training uses
   raw MSE for gradients; best checkpoint selected using deployed/clipped MSE.
   Both raw and deployed MSE are recorded. Single MSE avoids redundant noise loss.
   Recording-level split and canonical path overlap check; not a guarantee
   against duplicated audio under other filenames or shared speakers.
   Metrics assume time-aligned audio; undefined silent-reference/estimate
   SI-SDR values are omitted and valid counts are reported. Noise levels and
   recording source groups depend on filenames/paths. Inspect split CSVs.
   SoundFile/SciPy replaces librosa decoding/resampling; 16 kHz WAV is preferred.
   At the time of writing this original training guide, pipeline integration was not verified: full-width checkpoint keys and
   normalization match the supplied original denoiser, but confirm in your own
   pipeline. Half-width models need the matching architecture. For ONNX use
   the supplied Pi inference implementation; it supports both model widths.
   This is a supervised denoiser, not a language-specific ASR model. Assess
   Whisper WER/CER on held-out real Punjabi/Punglish speech before choosing a
   deployment model. Avoid repeatedly tuning against the final test set.

6. LOCAL SMOKE TESTS AT THE TIME OF SCRIPT PREPARATION
   Python syntax validation; synthetic audio CSV dry run; one-epoch CPU
   training with small width, validation, checkpoint, loss plot, full test;
   Torch/NumPy frontend parity (max error 2.76e-7), STFT/ISTFT round-trip
   (5.96e-8), full vs tiled CNN output (0 observed), BatchNorm folding
   (5.96e-8). ONNX packages were unavailable in this environment, so actual
   export, INT8 calibration, CUDA training and Raspberry Pi runs were not
   executed here. The scripts do not include trained weights or your dataset.
