# VaaniGo

### AI-Powered Punglish-to-English Speech Translation System

**Project Status: Under Active Development**

## Overview

VaaniGo is an AI-powered speech translation system designed to convert Punglish (Punjabi-English mixed speech) into English while handling background noise.

The project aims to integrate multiple AI models into a unified, cost-effective and portable speech translation system.

## System Architecture

Microphone Input
    ↓
Noise Suppression (CNN + BiLSTM)
    ↓
Speech Recognition (Whisper)
    ↓
Text-to-Text Translation
    ↓
Text-to-Speech
    ↓
English Audio Output

## Technologies

- Python
- Machine Learning
- Deep Learning
- CNN and BiLSTM
- Whisper
- Natural Language Processing
- Transformer Models
- Raspberry Pi 5 (Planned Deployment)

## Current Development Progress

- [x] Initial dataset collection and preparation
- [x] Noise suppression model development
- [x] Whisper model fine-tuning
- [x] Speech recognition testing
- [ ] Text-to-text translation model training
- [ ] Text-to-speech integration
- [ ] End-to-end system integration
- [ ] Offline Raspberry Pi deployment

## Project Objectives

- Reduce environmental background noise.
- Accurately recognise Punglish speech.
- Translate Punglish into English.
- Integrate multiple AI models into a single system.
- Enable cost-effective offline deployment.

## Future Work

Complete model training, integrate all four AI stages, evaluate system performance and optimise the pipeline for edge deployment.
