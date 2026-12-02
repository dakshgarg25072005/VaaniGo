# VaaniGo

### AI-Powered Punglish-to-English Speech Translation System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![AI](https://img.shields.io/badge/Artificial_Intelligence-00599C)
![Status](https://img.shields.io/badge/Status-Under_Development-orange)

## Project Overview

VaaniGo is an AI-powered speech-to-speech translation
system designed to translate Punglish (Punjabi-English
mixed speech) into English, particularly in noisy
environments.

The project focuses on deep learning, natural language
processing, speech recognition, noise suppression,
and multi-model system integration.

## Problem Statement

Conventional speech recognition and translation systems
can struggle with code-mixed regional languages,
background noise and limited computational resources.

VaaniGo aims to address these challenges through a
modular and cost-effective AI architecture.

## Proposed System Architecture

```mermaid
flowchart TD
    A[Microphone Input] --> B[CNN + BiLSTM Noise Suppression]
    B --> C[Whisper Speech Recognition]
    C --> D[NLLB Text Translation]
    D --> E[FastSpeech2 Speech Synthesis]
    E --> F[English Audio Output]
    style B fill:#daf5df,color:#000
    style C fill:#daf5df,color:#000
    style D fill:#fff0cc,color:#000
    style E fill:#fff0cc,color:#000
```

Green: Model training performed

Yellow: Under development

## Technologies Used

| Component | Technology |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Noise Suppression | CNN + BiLSTM |
| Speech Recognition | Whisper |
| Model Fine-Tuning | Transfer Learning and LoRA |
| Text Translation | NLLB |
| Speech Synthesis | FastSpeech2 |
| Planned Edge Deployment | Raspberry Pi 5 |

## Development Progress

| Module | Status |
|---|---|
| Dataset Collection and Preparation | Initial Phase Completed |
| CNN + BiLSTM Training | Completed |
| Whisper Fine-Tuning | Completed |
| Model Testing and Evaluation | Ongoing |
| Text-to-Text Translation | Under Development |
| Text-to-Speech | Under Development |
| End-to-End System Integration | Pending |
| Offline Edge Deployment | Planned |

## Repository Structure

- [Noise Suppression](./01_Noise_Suppression)
- [Speech Recognition](./02_Speech_Recognition)
- [Text Translation](./03_Text_Translation)
- [Text-to-Speech](./04_Text_To_Speech)
- [System Integration](./05_System_Integration)

## Training and Evaluation Results

### CNN + BiLSTM

Training scripts and performance visualisations for
the noise suppression model.

[View CNN Training Results](./01_Noise_Suppression/Results)

### Whisper

Fine-tuning scripts, transcription testing,
evaluation scripts and training results.

[View Whisper Training Results](./02_Speech_Recognition/Results)

## Technical Objectives

- Speech enhancement in noisy environments.
- Recognition of Punjabi-English mixed speech.
- Translation of Punglish text into English.
- Integration of multiple AI models.
- Reduction of end-to-end processing latency.
- Optimisation for resource-constrained devices.
- Reduced dependency on cloud infrastructure.

## Software Requirements

Dependency files are provided for model training,
speech recognition and planned Raspberry Pi deployment.

Training dependencies:

```bash
pip install -r requirements_train.txt
```

Individual modules may require additional datasets,
trained model weights and local configuration.

## Future Development

- Complete NLLB translation model development.
- Complete FastSpeech2 implementation.
- Integrate all four AI modules.
- Evaluate end-to-end translation performance.
- Optimise inference latency.
- Implement offline Raspberry Pi deployment.

## Project Status

VaaniGo is an ongoing engineering project.
Individual model training and evaluation are documented
in this repository.

Complete speech-to-speech integration and offline
deployment have not yet been completed.

Large model checkpoints and private training datasets
are not included in this repository.
