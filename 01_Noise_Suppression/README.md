# Noise suppression

The first stage of VaaniGo enhances microphone recordings before speech recognition. It uses a supervised residual convolutional neural network operating on magnitude spectrograms. The deployed implementation is a compact CNN; it does not contain a BiLSTM.

## Model

The seven convolutional layers learn a correction to the noisy log-magnitude spectrum. The inference frontend converts mono audio to 16 kHz, computes a centered STFT with a periodic Hann window (512 samples, 128-sample hop), and normalizes the log-magnitude. The enhanced magnitude is combined with the original noisy phase to reconstruct the waveform.

The final Pi prototype uses the half-width model with 21,217 parameters and a compact FP32 ONNX export (about 86.6 KB).

## Training and evaluation

The original corpus comprised 548 recordings (109 team-recorded clips and 439 Common Voice Punjabi clips). The source recordings were separated into 355 training, 39 validation and 154 test recordings before generating their noise variants. The test evaluation used six noise mixtures per source recording, for a total of 924 noisy clips. This partition is recording-level rather than speaker-level.

Both model widths were trained for up to 30 epochs, with checkpoint selection using validation loss.

| Model | Parameters | Mean SNR gain | Mean SI-SDR gain |
| --- | ---: | ---: | ---: |
| Full-width CNN | 83,905 | +3.95 dB | +3.91 dB |
| Half-width CNN | 21,217 | +3.34 dB | +3.36 dB |

In a Pi denoising-only comparison on a 7.34-second recording, the half-width FP32 model took 0.574 seconds and the INT8 export took 0.475 seconds. FP32 was retained based on the team's listening comparisons.

Enhancement can degrade already-clean speech and need not improve ASR. In a paired V1 Whisper validation comparison across 39 recordings, the denoised condition had WER 2.83 percentage points higher than the noisy condition.

[Training curve and evaluation details](Results/)

## Training

Install a suitable CUDA-enabled PyTorch build on the training computer, then install the remaining [training requirements](../requirements_train.txt). Provide aligned noisy/clean waveform pairs as documented in the [original training guide](README.txt).

```bash
python train_cnn_combined.py --dry-run
python train_cnn_combined.py --width 0.5 --out-dir cnn_combined_half
```

Run these commands from this module directory and adjust dataset paths using the CLI options to match the local machine. Use a new output directory to avoid modifying previous experiments.

## Inference on Raspberry Pi

Install the [denoising inference requirements](../requirements_pi.txt). Provide the trained FP32 ONNX model and its matching deployment configuration from the same training run.

```bash
python pi_infer.py noisy.wav denoised.wav --model cnn_fp32.onnx
```

An aligned clean reference may be supplied with `--reference clean.wav` to calculate signal-quality metrics. The script runs on WAV files; recording and translation are handled by the [full integration](../05_System_Integration/).

The training dataset, raw recordings and trained weights are kept outside the public repository.
