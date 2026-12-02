"""
English text -> speech through the speakers, using pretrained FastSpeech 2 (Conformer) + HiFi-GAN.
No training needed and no fairseq: it runs on the same `transformers` you already have.

    pip install g2p-en          # only new package (sounddevice is already installed)
    from tts_speak import speak
    speak("Where is your phone?")

Model: espnet/fastspeech2_conformer_with_hifigan (Hugging Face Hub, ~300 MB, downloaded once).
"""
import re
import time

import numpy as np
import sounddevice as sd
import torch
from transformers import FastSpeech2ConformerTokenizer, FastSpeech2ConformerWithHifiGan

TOKENIZER_ID = "espnet/fastspeech2_conformer"
MODEL_ID = "espnet/fastspeech2_conformer_with_hifigan"
SAMPLE_RATE = 22050
OUTPUT_DEVICE = None          # None = default speakers

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading FastSpeech2 TTS...")
_tokenizer = FastSpeech2ConformerTokenizer.from_pretrained(TOKENIZER_ID)
_model = FastSpeech2ConformerWithHifiGan.from_pretrained(MODEL_ID).to(_device).eval()
print("TTS loaded on", _device)


def _clean(text):
    text = (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"'))
    text = re.sub(r"[^A-Za-z0-9 ,.'?!\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def synthesize(text):
    """Returns (float32 waveform, sample_rate), or (None, None) for empty text."""
    text = _clean(text)
    if not text:
        return None, None
    input_ids = _tokenizer(text, return_tensors="pt")["input_ids"].to(_device)
    with torch.inference_mode():
        out = _model(input_ids, return_dict=True)
    wav = out["waveform"].squeeze().detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1.0:
        wav = wav / peak
    return wav, SAMPLE_RATE


def speak(text, wait=True):
    """Synthesize and play. Returns synthesis time in seconds."""
    t0 = time.perf_counter()
    wav, rate = synthesize(text)
    t = time.perf_counter() - t0
    if wav is None:
        return 0.0
    sd.play(wav, rate, device=OUTPUT_DEVICE)
    if wait:
        sd.wait()
    return t


if __name__ == "__main__":
    for line in ["Hello, this is a test.", "Where is your phone?", "I am going to the market."]:
        print(line, f"-> synthesis {speak(line):.2f}s")
