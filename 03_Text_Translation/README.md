# Punglish to English translation

VaaniGo takes the Roman-script transcript from Whisper and translates it into English for the speech synthesiser. The Raspberry Pi 4 runs Indic Chat V3 locally using CTranslate2 and INT8 weights.

In one microphone trial, Whisper produced `tu ki kar reha han` and the translator returned **What are you doing?**

## Validation results

We fine-tuned `altslate/indic-chat-mt-small` with LoRA on 1,194 sentence pairs. We compared both versions below on the same 166 written inputs. The 244 reserved test pairs were excluded from model selection and scoring.

| V3 model | BLEU | chrF | Exact match |
| --- | ---: | ---: | ---: |
| Merged model | 46.83 | 62.75 | 44.58% |
| INT8 export used on the Pi | 47.38 | 63.19 | 45.18% |

The INT8 model matched the reference on 75 of 166 inputs. Exact match ignores case and extra whitespace but counts punctuation. The scores cover text translation only. They do not measure the effect of microphone noise, transcription errors or speech playback.

We selected epoch 12 by averaging chrF across the 55 original and 111 handwritten validation examples, giving each group equal weight. This explains why the macro chrF in the training graph differs from the corpus chrF above. Training stopped after epoch 16.

![BLEU and macro chrF during the 16 epochs of the V3 run](v3_training.png)

[View the per-epoch metrics](v3_epoch_metrics.csv) · Final export results appear in Table 5.3 of the VaaniGo capstone report.

## Run a local text translation

Run the commands from this folder. The trained weights and private sentence pairs are excluded. Live mode requires the complete exported V3 directory, including the CTranslate2 model and vocabulary files, `sentencepiece.bpe.model` and `native_tokenizer.json`. Put that directory beside the script as `indic_chat_v3_int8` or use the path to your own V3 export.

```bash
python -m pip install -r requirements_indic_pi.txt
python convert_indic_v3.py --live --model indic_chat_v3_int8
```

Type a Punglish sentence and press Enter. A blank line ends the session. The live command takes text input. Microphone capture and playback belong to the integration program.

## Training and conversion

Training needs a CUDA-enabled installation of PyTorch. Install it separately, then install the training requirements. The base model needs to be available locally or downloadable at setup time.

Place `train.csv`, `validation.csv` and `test_locked.csv` in a private directory outside the repository. Each UTF-8 file needs the columns `source,target,block,origin`. The validation blocks are `original` and `handwritten`. The dry run reads the three files to check for overlap without generating translations.

```bash
python -m pip install -r requirements_indic_train.txt
python train_indic_chat.py --data-dir ../../private_data --dry-run
```

The V3 run used the following settings. The script defaults correspond to an earlier experiment, so the rank, patience and epoch limit matter.

```bash
python train_indic_chat.py --data-dir ../../private_data --out-dir indic_chat_v3_rank32 --rank 32 --epochs 25 --patience 4 --batch-size 2 --grad-accum 8 --lr 2e-5 --dropout 0.1 --beams 4 --seed 42
```

For the original V3 evaluation setup, the converter reads `best_model/`, `validation_manifest.csv` and `validation_predictions.csv` from `indic_chat_v3_rank32/`. It expects 166 matching validation rows and a new destination directory.

```bash
python convert_indic_v3.py --model indic_chat_v3_int8
```

Review the generated validation report before deployment. Keep generated run folders, models, manifests, prediction files and live transcripts out of public commits.

## Optional comparison tools

- `verify_indic_finalists.py` reloads the V3 and V4 models and compares their predictions with the saved validation records.
- `compare_indic_live.py` collects fresh typed sentences and compares the two models side by side.

Both tools require the original run folders `indic_chat_v3_rank32/` and `indic_chat_v4_final/` with their saved models and manifests, plus a CUDA GPU with BF16 support. They are separate from the Pi runtime.
