# Whisper retraining results

These archived curves document controlled Whisper training experiments. They are validation metrics, not scores for the earlier Punglish Small checkpoint used in the final Pi prototype.

## Training loss

![Whisper archived training loss](loss_graph.png)

## Word error rate

![Whisper archived word error rate](wer_graph.png)

## Character error rate

![Whisper archived character error rate](cer_graph.png)

## Sentence accuracy

![Whisper archived normalized sentence accuracy](accuracy_graph.png)

WER and CER measure edit distance relative to reference words and characters respectively; lower values are better. Sentence accuracy measures exact normalized transcript matches. Roman-script spelling variation and punctuation normalization affect these metrics.

## Summary of controlled comparisons

| Version | Clean validation WER | Clean validation CER |
| --- | ---: | ---: |
| V1 | 49.39% | 17.09% |
| V2 | 55.87% | 20.71% |
| V3 | 49.39% | 16.54% |
| V4 | 56.28% | 19.53% |

The clean validation group contains 39 original recordings. For matched noisy validation, V3 yielded WER 54.25% and V1 yielded 54.66%. V3's pooled clean/noisy WER was 54.54%. Results are not a held-out-speaker benchmark.

The final prototype instead uses the earlier Whisper Small checkpoint chosen after informal live comparison. A matched evaluation of this checkpoint is future work.

[Speech recognition module](../README.md) · [Integrated prototype](../../05_System_Integration/)
