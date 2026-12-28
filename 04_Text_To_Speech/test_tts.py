"""Offline checks for the English voice. Set VAANIGO_TEST_MODELS=1 to run real inference."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

import tts_infer as tts


def read_pcm(path):
    with wave.open(str(path), "rb") as src:
        info = src.getnchannels(), src.getsampwidth(), src.getframerate()
        samples = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
    return info, samples


class SpeechTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "voice.wav"

    def test_stress_and_punctuation(self):
        phones = ["W", "AH1", "T", " ", "?"]
        mapping = {"W": 67, "AH1": 9, "T": 58, "?": 77}
        ids = tts._phone_ids(phones, mapping)
        np.testing.assert_array_equal(ids, [67, 9, 58, 77])
        self.assertEqual(ids.dtype, np.int64)

    def test_empty_translation(self):
        with self.assertRaises(ValueError):
            tts.synthesize("  ", self.output)
        self.assertFalse(self.output.exists())

    def test_only_punctuation(self):
        with self.assertRaises(ValueError):
            tts._phone_ids(["?", "!"], {"?": 77, "!": 78})

    def test_pcm_clipping(self):
        tts._write(self.output, np.array([-1.25, 0, 1.4]))
        info, samples = read_pcm(self.output)
        self.assertEqual(info, (1, 2, 22050))
        np.testing.assert_array_equal(samples, [-32767, 0, 32767])

    def test_playback_adds_one_tone_without_changing_saved_audio(self):
        tts._write(self.output, np.array([0.2, 0.5, -0.5]))
        original = self.output.read_bytes()
        _, voice = read_pcm(self.output)

        def fake_player(command, check):
            self.assertTrue(check)
            self.assertEqual(command[0], "pw-play")
            _, played = read_pcm(command[1])
            tone = played[:2 * tts.RATE]
            self.assertEqual(np.argmax(np.abs(np.fft.rfft(tone))), 1200)
            np.testing.assert_array_equal(played[2 * tts.RATE:], voice)

        with patch.object(tts.subprocess, "run", side_effect=fake_player) as player:
            tts._play(self.output)
            player.assert_called_once()
        self.assertEqual(self.output.read_bytes(), original)

    @unittest.skipUnless(os.getenv("VAANIGO_TEST_MODELS") == "1", "Local voice test disabled")
    def test_offline_synthesis(self):
        with patch("socket.socket.connect", side_effect=AssertionError("Network call")):
            for sentence in ("What are you doing?", "The capstone project finally ended.",
                             "My phone is charging."):
                with self.subTest(sentence=sentence):
                    tts.synthesize(sentence, str(self.output))
                    info, audio = read_pcm(self.output)
                    self.assertEqual(info, (1, 2, 22050))
                    self.assertGreater(audio.size, tts.RATE // 4)
                    self.assertTrue(np.any(audio))
                    print(f"{sentence} {len(audio) / tts.RATE:.2f} s")


if __name__ == "__main__":
    unittest.main()
