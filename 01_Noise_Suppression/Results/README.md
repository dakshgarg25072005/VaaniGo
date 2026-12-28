# CNN training and results

![Archived CNN training and validation loss curve](loss_graph.png)

The training script records raw and deployed (clipped) mean squared error. Validation deployed MSE is used for checkpoint selection. The archived curve illustrates training behavior; the table below summarizes the two final model-width evaluations from the capstone report.

| Metric | Full-width | Half-width |
| --- | ---: | ---: |
| Trainable parameters | 83,905 | 21,217 |
| Mean SNR improvement | +3.95 dB | +3.34 dB |
| Mean SI-SDR improvement | +3.91 dB | +3.36 dB |

The best half-width validation MSE was approximately 0.00042656. Test results cover 924 mixtures derived from 154 original recordings.

The final system uses the half-width FP32 ONNX model to balance enhancement quality, size and compute. Signal improvement is not equivalent to recognition or translation accuracy. Cleaner recordings may be degraded by enhancement, and the paired Whisper comparison did not establish a WER improvement.

[Model description and reproduction steps](../README.md) · [End-to-end deployment](../../05_System_Integration/)
