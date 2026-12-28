# Speech recognition

VaaniGo converts Punjabi–English mixed speech into Roman-script Punglish text using a fine-tuned Whisper Small model. The transcript is sent to the [Indic Chat translator](../03_Text_Translation/).

## Final deployed model

The original Punglish Whisper Small checkpoint performed better in the team's informal live listening/transcription comparisons and was selected for deployment. The merged model was exported to CTranslate2 INT8 (approximately 248.2 MB, compared with approximately 970 MB before compression) for CPU inference on the Raspberry Pi 4.

The later controlled retraining experiments below use separate checkpoints. Their numerical validation results should not be attributed to the deployed original model.

## Controlled fine-tuning experiments

Several approaches were evaluated using clean, noisy and denoised recordings. The refined scripts reuse the CNN source-recording splits to help prevent recordings from overlapping across training and validation.

| Experimental version | Clean validation WER | Clean validation CER |
| --- | ---: | ---: |
| V1 | 49.39% | 17.09% |
| V2 | 55.87% | 20.71% |
| V3 | 49.39% | 16.54% |
| V4 | 56.28% | 19.53% |

Clean validation used 39 recordings. V3 also achieved a pooled WER of 54.54% on its clean and noisy validation conditions. The controlled results show that recognition still has substantial room for improvement.

[Archived training curves and evaluation notes](Results/)

## Scripts

| File | Purpose |
| --- | --- |
| `train_whisper_refined.py` | Full Whisper fine-tuning and controlled training variants |
| `train_whisper_lora.py` | Parameter-efficient LoRA experiments |
| `whisper_data.py` | Dataset loading, preprocessing and recording-level splits |
| `evaluate_whisper.py` | WER/CER and paired noisy/denoised evaluation |
| `transcribe_whisper.py` | Transcribe a saved recording |
| `test_whisper_live.py` | Test a compatible saved model with microphone input |

## Training and live testing

Use a CUDA-enabled training environment and the [Whisper requirements](requirements_whisper.txt). The [original training guide](README_whisper.txt) describes the dataset format, local paths, experiment settings and evaluation commands.

From this module directory:

```bash
python -m pip install -r requirements_whisper.txt
python train_whisper_refined.py --dry-run
```

Edit the model path in `test_whisper_live.py` to point to a compatible saved Hugging Face Whisper model and run it on a computer with a working microphone. This is a development testing script. For the original CTranslate2 INT8 model on the Pi, follow the [deployment guide](../05_System_Integration/).

The trained model weights, private recordings and manifests are excluded from Git.
