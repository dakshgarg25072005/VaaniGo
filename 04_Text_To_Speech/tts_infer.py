"""Offline English speech for VaaniGo. Use synthesize(text, output) from Python."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np

RATE = 22050
DEFAULT_DIR = Path(__file__).resolve().parent / "tts_models"


def _phonemizer(root):
    import nltk

    data = str(root / "nltk_data")
    if Path(data).is_dir() and data not in nltk.data.path:
        nltk.data.path.insert(0, data)
    # g2p-en 2.1.0 tries to download two missing ZIPs at import time.
    # Check them first so an offline device fails promptly with a useful error.
    for resource in ("corpora/cmudict.zip", "taggers/averaged_perceptron_tagger.zip",
                     "taggers/averaged_perceptron_tagger_eng/"):
        try:
            nltk.data.find(resource)
        except LookupError as exc:
            raise RuntimeError(f"Missing {resource}. Follow the README setup steps.") from exc

    from g2p_en import G2p
    return G2p()


@lru_cache(maxsize=1)
def _load(root):
    import onnxruntime as ort

    acoustic_dir = root / "fastspeech2_ljspeech_onnx_1.1.0"
    acoustic = acoustic_dir / "fastspeech2_ljspeech.onnx"
    vocoder = root / "hifigan_ljspeech_onnx_1.1.0" / "hifigan_ljspeech.onnx"
    dictionary = acoustic_dir / "phone_id_map.txt"
    for path in (dictionary, acoustic, vocoder):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Check VAANIGO_TTS_DIR or run prepare_tts.py.")
    mapping = {}
    for line in dictionary.read_text(encoding="utf-8").splitlines():
        if line.strip():
            token, index = line.split()
            mapping[token] = int(index)
    phonemize = _phonemizer(root)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

    def session(path):
        return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    return phonemize, mapping, session(acoustic), session(vocoder)


def _phone_ids(phones, mapping):
    # Preserve the stress digits in ARPAbet and the LJSpeech punctuation tokens.
    tokens = [p for p in phones if p in mapping and not p.startswith("<")]
    if not any(p[0].isupper() for p in tokens):
        raise ValueError("No English phonemes found. Enter a short English sentence.")
    return np.asarray([mapping[p] for p in tokens], dtype=np.int64)


def _generate(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The English translation is empty.")
    root = Path(os.environ.get("VAANIGO_TTS_DIR", DEFAULT_DIR)).expanduser().resolve()
    phonemize, mapping, acoustic, vocoder = _load(root)
    ids = _phone_ids(phonemize(text.strip()), mapping)
    mel = acoustic.run(None, {"text": ids})[0]
    if mel.ndim != 2 or mel.shape[1] != 80 or not mel.size or not np.isfinite(mel).all():
        raise ValueError("FastSpeech 2 returned an invalid mel spectrogram.")
    audio = vocoder.run(None, {"logmel": np.ascontiguousarray(mel, dtype=np.float32)})[0]
    if audio.ndim == 2 and audio.shape[1] == 1:
        audio = audio[:, 0]
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("HiFi-GAN returned an invalid mono waveform.")
    if np.max(np.abs(audio)) < 1 / 32767:
        raise ValueError("HiFi-GAN produced silence.")
    return audio


def _write(path, audio):
    pcm = np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(pcm.tobytes())


def synthesize(text, output="tts_output.wav"):
    """Write a speech-only PCM WAV and return its path. Playback belongs to the caller."""
    destination = Path(output).expanduser()
    if destination.suffix.lower() != ".wav":
        raise ValueError("Use a .wav output path.")
    audio = _generate(text)
    _write(destination, audio)
    return destination


def _play(path):
    # The standalone GPIO program handles its own tone and never calls this function.
    with wave.open(str(path), "rb") as src:
        speech = src.readframes(src.getnframes())
    t = np.arange(2 * RATE) / RATE
    tone = np.rint(32767 * 0.0375 * np.sin(2 * np.pi * 600 * t)).astype("<i2")
    with TemporaryDirectory(prefix="vaanigo_tts_") as tmp:
        playback = Path(tmp) / "playback.wav"
        with wave.open(str(playback), "wb") as out:
            out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            out.writeframes(tone.tobytes() + speech)
        subprocess.run(["pw-play", str(playback)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Short English sentence")
    parser.add_argument("-o", "--output", default="tts_output.wav", help="Destination WAV")
    parser.add_argument("--play", action="store_true", help="Play via PipeWire with a wake tone")
    args = parser.parse_args()
    try:
        path = synthesize(args.text, args.output)
        print(f"Saved {path} ({RATE} Hz mono)")
        if args.play:
            _play(path)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"TTS failed. {exc}\n")


if __name__ == "__main__":
    main()
