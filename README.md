# VaaniGo

**An offline Punjabi–English (Punglish) speech-to-speech translator on Raspberry Pi.**

VaaniGo helps speakers who naturally mix Punjabi and English communicate in English, even in places with background noise or limited internet connectivity. It records a short utterance, reduces background noise, transcribes it into Roman-script Punglish, translates the text and plays the English translation aloud.

Developed as a B.Tech capstone project at Thapar Institute of Engineering & Technology, Patiala (December 2026).

`Python` · `Deep Learning` · `Edge AI` · `Raspberry Pi 4` · `ONNX Runtime` · `CTranslate2`

## Working prototype

<p align="center">
  <img src="05_System_Integration/model.webp" width="800" alt="VaaniGo physical prototype showing the Raspberry Pi, microphone, Bluetooth speaker and breadboard controls">
</p>

*Final VaaniGo hardware prototype.*

- Standalone operation after initial setup, using physical buttons, LED indicators and a Bluetooth speaker.
- All four AI inference stages run locally. No cloud translation API or internet connection is required during operation.
- Fine-tuned speech recognition and translation models, with a compact CNN for speech enhancement.
- Optimized CPU deployment using FP32 ONNX and INT8 CTranslate2 exports.
- Safe shutdown and audio feedback through the physical controls.

One recorded demonstration:

> **Input transcript:** tu ki kar reha han  
> **English output:** What are you doing?

The prototype translates one short utterance at a time. It is not a continuous simultaneous interpreter.

## System architecture

```mermaid
flowchart TD
    A["USB microphone · 16 kHz mono"] --> B["Noise suppression<br/>Residual spectrogram CNN · FP32 ONNX"]
    B --> C["Speech recognition<br/>Punglish Whisper Small · INT8"]
    C --> D["Text translation<br/>Indic Chat V3 · INT8"]
    D --> E["Speech synthesis<br/>FastSpeech 2 + HiFi-GAN · ONNX"]
    E --> F["Bluetooth speaker · spoken English"]
```

| Stage | Model and implementation |
| --- | --- |
| Noise suppression | Half-width residual spectrogram CNN; 21,217 parameters, FP32 ONNX |
| Speech recognition | Original fine-tuned Punglish Whisper Small, exported to CTranslate2 INT8 |
| Text translation | Indic Chat V3, LoRA fine-tuned and exported to CTranslate2 INT8 |
| Text-to-speech | Pretrained English FastSpeech 2 and HiFi-GAN; no additional TTS training |
| Embedded integration | Raspberry Pi 4 Model B, 4 GB RAM; GPIO controls, PipeWire and Bluetooth audio |

## Results

### Model evaluation

| Component | Recorded evaluation |
| --- | --- |
| Noise suppression | +3.34 dB mean SNR improvement and +3.36 dB mean SI-SDR improvement on 924 noisy test clips using the selected compact model |
| Whisper retraining experiment | V3 achieved 49.39% word error rate (WER) and 16.54% character error rate (CER) on 39 clean validation recordings |
| Indic Chat V3 INT8 | BLEU 47.38, chrF 63.19 and 45.18% normalized sentence exact match on 166 validation inputs |

The deployed Whisper checkpoint is the earlier Punglish Small model selected through informal live comparison, rather than the V3 model in the validation table. Its WER was not measured on the same controlled set. The reported CNN signal-quality gains do not guarantee improved transcription. Translation metrics use written input, not microphone recordings or complete end-to-end outputs. The reserved 244-pair translation test set was not scored.

See the [CNN results](01_Noise_Suppression/Results/), [Whisper experiments](02_Speech_Recognition/Results/) and [Indic Chat V3 evaluation](03_Text_Translation/) for details and training curves.

### Raspberry Pi demonstration

![Elapsed time for the two recorded end-to-end prototype trials](05_System_Integration/integration_latency.png)

| Metric | Terminal trial | GPIO button trial |
| --- | ---: | ---: |
| Processing after recording | 17.07 s | 23.20 s |
| Capture through completed playback | ~27.27 s | ~34.88 s |
| Peak process memory | 1,767 MiB | 1,707 MiB |

These two trials were recorded on the original Pi installation on 5 December 2026. They illustrate working inference on affordable hardware, not a statistically representative latency benchmark. [Recorded timings and deployment details](05_System_Integration/).

## Repository structure

| Directory | Contents |
| --- | --- |
| [01_Noise_Suppression](01_Noise_Suppression/) | CNN training, ONNX inference and training results |
| [02_Speech_Recognition](02_Speech_Recognition/) | Whisper fine-tuning, LoRA experiments, transcription, live testing and evaluation |
| [03_Text_Translation](03_Text_Translation/) | Indic Chat training, model conversion and V3 validation |
| [04_Text_To_Speech](04_Text_To_Speech/) | English TTS model preparation, inference, tests and example audio |
| [05_System_Integration](05_System_Integration/) | Complete translation pipeline, standalone controls, hardware wiring, service template and measurements |

## Hardware

- Raspberry Pi 4 Model B (4 GB), Raspberry Pi OS 64-bit
- 32 GB USB boot storage, cooling module and 5 V / 3 A power supply
- PCM2902 USB audio input and M412SP Bluetooth speaker
- Two push buttons, breadboard, jumper wires, resistors and status LEDs

The power button supports wake-up from a halted state when the supply remains connected; a three-second hold requests shutdown. The recording button starts a capture while the device is ready. LEDs and tones provide status feedback.

[Hardware connections and controls](05_System_Integration/hardware.md)

## Getting started

Clone the project and follow the [Raspberry Pi deployment guide](05_System_Integration/README.md).

```bash
git clone https://github.com/dakshgarg25072005/VaaniGo.git
cd VaaniGo
```

The trained CNN, Whisper and Indic Chat weights, complete exported tokenizer files, and private training data are not included. A fresh installation requires the model assets, Python and OS dependencies, a configured microphone and available local speaker. The TTS module provides a model-preparation script for the pretrained English voice. Internet access may be needed during initial provisioning; inference runs offline afterward.

For the software checks after installing the relevant dependencies:

```bash
python -m unittest discover -s 04_Text_To_Speech -p "test_tts.py" -v
python -m unittest discover -s 05_System_Integration -p "test_integration.py" -v
```

The repository includes a compatible TTS helper and portable integration paths prepared from the original deployment. Their software tests have passed in a development environment. A fresh Pi installation and automatic startup of this packaged version still require hardware verification. The original prototype completed offline operation with the laptop disconnected.

## Project Documentation

- [Technical Project Report](06_Project_Documentation/VaaniGo_Project_Report_Public.pdf)
- [Final Project Poster](06_Project_Documentation/VaaniGo_Project_Poster_Public.pdf)


## Next steps

- Reduce Whisper inference latency and investigate silence-based recording.
- Evaluate more speakers, noise conditions and conversational utterances using held-out data.
- Validate the final deployed recogniser and measure full-pipeline translation quality.
- Develop a compact enclosure and verify repeatable cold-boot and audio reconnection behavior.
