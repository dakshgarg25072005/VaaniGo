"""Simulated integration tests. Use numpy and soundfile from the Pi requirements."""
import contextlib
import importlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import connect_audio


class FakeButton:
    def __init__(self, pin, **kwargs):
        self.pin = pin
        self.kwargs = kwargs
        self.is_pressed = False
        self.when_held = self.when_pressed = None
        self.closed = False
        buttons[pin] = self

    def close(self):
        self.closed = True


class FakeLED:
    def __init__(self, pin, initial_value=False):
        self.pin = pin
        self.history = [initial_value]
        self.value = initial_value
        self.closed = False
        leds[pin] = self

    def on(self):
        self.value = True
        self.history.append(True)

    def off(self):
        self.value = False
        self.history.append(False)

    def toggle(self):
        self.value = not self.value
        self.history.append(self.value)

    def close(self):
        self.closed = True


class FakeEvent:
    def __init__(self):
        self.flag = False
        events.append(self)
        self.index = len(events) - 1

    def is_set(self):
        return self.flag

    def set(self):
        self.flag = True

    def clear(self):
        self.flag = False

    def wait(self, seconds=None):
        if self.index == 1 and not self.flag:
            buttons[17].when_pressed()
        return self.flag


buttons, leds, events = {}, {}, []
voice = np.full(2205, 0.25, dtype=np.float32)


def fake_module(name, **items):
    m = types.ModuleType(name)
    for key, value in items.items():
        setattr(m, key, value)
    return m


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        buttons.clear()
        leds.clear()
        events.clear()
        self.calls = []
        self.files = []
        self.gpio = False
        self.allow_shutdown = False
        self.den = []
        self.transcribed = []
        self.translated = []
        self.spoken = []
        self.model_paths = []

    def models(self):
        def cnn(path, threads):
            self.model_paths.append(path.name)
            return object()

        def denoise(audio, runner):
            self.den.append(len(audio))
            return audio, 0.01

        def whisper(path, **kwargs):
            self.model_paths.append(Path(path).name)
            assert kwargs["local_files_only"] and kwargs["compute_type"] == "int8"

            def transcribe(audio, **options):
                self.transcribed.append(options["language"])
                return iter([types.SimpleNamespace(text="tu ki kar reha han")]), None
            return types.SimpleNamespace(transcribe=transcribe)

        def translator(path, threads):
            self.model_paths.append(path.name)

            def translate(text):
                self.translated.append(text)
                return "What are you doing?"
            return types.SimpleNamespace(translate=translate)

        def synthesize(text, path):
            self.spoken.append(text)
            sf.write(path, voice, 22050, subtype="PCM_16")
            return Path(path)

        return {
            "gpiozero": fake_module("gpiozero", Button=FakeButton, LED=FakeLED),
            "pi_infer": fake_module("pi_infer", make_onnx_runner=cnn, denoise=denoise),
            "faster_whisper": fake_module("faster_whisper", WhisperModel=whisper),
            "convert_indic_v3": fake_module("convert_indic_v3", Translator=translator),
            "tts_infer": fake_module("tts_infer", synthesize=synthesize),
        }

    def run_command(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[0] == "timeout":
            if self.gpio:
                self.assertTrue(leds[22].value)
            self.assertIn("7s", cmd)
            self.assertIn("--rate=16000", cmd)
            sf.write(cmd[-1], np.zeros(7 * 16000, dtype=np.float32), 16000, subtype="PCM_16")
            return types.SimpleNamespace(returncode=124)
        if cmd[0] == "pw-play":
            name = Path(cmd[-1]).name
            audio, rate = sf.read(cmd[-1], dtype="float32")
            self.files.append((name, audio, rate))
            if self.gpio and name == "playback.wav":
                self.assertTrue(leds[23].value)
                buttons[3].when_held()
            return types.SimpleNamespace(returncode=0)
        if cmd[0] == "sudo" and self.allow_shutdown:
            self.assertEqual(cmd, ["sudo", "-n", "/usr/sbin/shutdown", "-h", "now"])
            self.assertTrue(all(x.closed and not x.value for x in leds.values()))
            return types.SimpleNamespace(returncode=0)
        self.fail(f"Unexpected command {cmd[0]}")

    def load_scripts(self, tmp):
        self.enterContext(patch.dict(sys.modules, self.models()))
        self.enterContext(patch.dict("os.environ", {"VAANIGO_HOME": tmp}, clear=False))
        for name in ("vaani_go", "vaani_standalone_v2"):
            sys.modules.pop(name, None)
            self.addCleanup(sys.modules.pop, name, None)
        cli = importlib.import_module("vaani_go")
        self.assertEqual(cli.BASE, Path(tmp))
        self.enterContext(patch.object(cli, "health"))
        return cli

    def check_translation(self):
        self.assertEqual(self.model_paths, ["cnn_fp32.onnx", "whisper_original_int8", "indic_chat_v3_int8"])
        self.assertEqual(self.den, [112000])
        self.assertEqual(self.transcribed, ["pa"])
        self.assertEqual(self.translated, ["tu ki kar reha han"])
        self.assertEqual(self.spoken, ["What are you doing?"])
        playback = next(x for x in self.files if x[0] == "playback.wav")
        self.assertEqual(playback[2], 22050)
        self.assertEqual(len(playback[1]), 2 * 22050 + len(voice))
        tone = playback[1][:44100]
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(tone))), 1200)
        np.testing.assert_allclose(playback[1][44100:], voice, atol=1 / 32768)
        for cmd in self.calls:
            if cmd[0] == "pw-play" or cmd[0] == "timeout":
                self.assertFalse(Path(cmd[-1]).exists(), "Temporary audio was left behind")

    def test_terminal_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = self.load_scripts(tmp)
            with patch("builtins.input", side_effect=["", "q"]), \
                    patch.object(cli.subprocess, "run", side_effect=self.run_command), \
                    contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            self.check_translation()

    def test_explicit_shutdown_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.load_scripts(tmp)
            app = importlib.import_module("vaani_standalone_v2")
            self.gpio = True
            self.allow_shutdown = True
            with patch.object(app, "Event", FakeEvent), \
                    patch.object(app.subprocess, "run", side_effect=self.run_command), \
                    patch.object(sys, "argv", ["vaani_standalone_v2.py", "--shutdown"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                app.main()
            self.check_translation()
            shutdown = [cmd for cmd in self.calls if cmd[0] == "sudo"]
            self.assertEqual(len(shutdown), 1)
            self.assertEqual(self.calls[-1], shutdown[0])

    def test_button_pipeline_and_safe_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.load_scripts(tmp)
            app = importlib.import_module("vaani_standalone_v2")
            self.gpio = True
            with patch.object(app, "Event", FakeEvent), \
                    patch.object(app.subprocess, "run", side_effect=self.run_command), \
                    patch.object(sys, "argv", ["vaani_standalone_v2.py"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                app.main()
            self.check_translation()
            self.assertTrue(buttons[3].closed and buttons[17].closed)
            self.assertEqual(buttons[3].kwargs["hold_time"], 3)
            self.assertTrue(all(x.closed and not x.value for x in leds.values()))
            self.assertTrue(all(True in leds[pin].history for pin in (22, 23, 24, 27)))
            self.assertEqual([(name, len(samples) / rate) for name, samples, rate in self.files],
                             [("tone.wav", 2.0), ("playback.wav", 2.1), ("tone.wav", 3.0)])
            self.assertFalse(any(cmd[0] == "sudo" for cmd in self.calls))

    def test_audio_nodes(self):
        def node(id, name, kind):
            return {"id": id, "type": "PipeWire:Interface:Node",
                    "info": {"props": {"node.name": name, "media.class": kind}}}
        devices = [node(4, "bluez_output.00_11_22_33_44_55.1", "Audio/Sink"),
                   node(8, "alsa_input.usb-mic", "Audio/Source"),
                   node(9, "alsa_input.other", "Audio/Source")]
        mac = "00:11:22:33:44:55"
        self.assertEqual(connect_audio.select_nodes(devices, mac, "alsa_input.usb-mic"), (4, 8))
        self.assertEqual(connect_audio.select_nodes(devices, mac, "missing"), (4, None))
        self.assertEqual(connect_audio.select_nodes(devices, "AA:BB:CC:DD:EE:FF", "missing"), (None, None))

    def test_audio_reconnect(self):
        devices = [{"id": 42, "type": "PipeWire:Interface:Node",
                    "info": {"props": {"node.name": "bluez_output.00_11_22_33_44_55.1", "media.class": "Audio/Sink"}}},
                   {"id": 53, "type": "PipeWire:Interface:Node",
                    "info": {"props": {"node.name": "mic", "media.class": "Audio/Source"}}}]
        from json import dumps
        with patch.object(connect_audio.subprocess, "run") as run, \
                patch.object(connect_audio.subprocess, "check_output", return_value=dumps(devices)), \
                contextlib.redirect_stdout(io.StringIO()):
            connect_audio.choose_audio("00:11:22:33:44:55", "mic")
        self.assertEqual([c.args[0] for c in run.call_args_list][-2:],
                         [["wpctl", "set-default", "42"], ["wpctl", "set-default", "53"]])


if __name__ == "__main__":
    unittest.main()
