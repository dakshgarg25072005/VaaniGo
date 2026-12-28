"""Physical controls for the VaaniGo Raspberry Pi prototype."""
import argparse
import sys
import time
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from vaani_go import BASE, health

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from pi_infer import make_onnx_runner, denoise
from convert_indic_v3 import Translator

# Use the already-installed Debian GPIO packages without changing the AI venv.
sys.path.append('/usr/lib/python3/dist-packages')
from gpiozero import LED, Button

SECONDS = 7
THREADS = 4
STARTUP_BEEP_SECONDS = 2  # One continuous tone; tested speaker wake duration.
SHUTDOWN_BEEP_SECONDS = 3


def play_tone(seconds):
    """Play one continuous notification tone using the existing audio stack."""
    rate = 22050
    t = np.arange(int(seconds * rate), dtype=np.float64) / rate
    tone = (0.0375 * np.sin(2 * np.pi * 600 * t)).astype(np.float32)
    with TemporaryDirectory(prefix="vaani_tone_") as folder:
        path = Path(folder) / "tone.wav"
        sf.write(path, tone, rate, subtype="PCM_16")
        subprocess.run(["pw-play", str(path)], check=True, timeout=15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shutdown', action='store_true',
                        help='Allow actual safe shutdown on a 3-second power hold')
    args = parser.parse_args()
    stop = Event()
    request = Event()
    ready = Event()
    leds = {}
    power = record = None
    shutdown_requested = False

    def status(name=None):
        # Red is a power/application status indicator, independent of activity.
        for key, led in leds.items():
            if key == 'red':
                continue
            if key == name:
                led.on()
            else:
                led.off()

    def flash_error():
        """Blink yellow for three seconds, keeping red on."""
        status()
        yellow = leds.get('yellow')
        if yellow is None:
            return
        deadline = time.monotonic() + 3.0
        try:
            while not stop.is_set() and time.monotonic() < deadline:
                yellow.toggle()
                stop.wait(min(0.25, max(0.0, deadline - time.monotonic())))
        finally:
            yellow.off()

    def record_pressed():
        if ready.is_set() and not stop.is_set():
            ready.clear()
            request.set()

    def power_held():
        ready.clear()
        stop.set()
        print('\nPower held for 3 seconds; stopping safely.', flush=True)

    try:
        power = Button(3, pull_up=True, bounce_time=0.1, hold_time=3)
        record = Button(17, pull_up=True, bounce_time=0.1)
        if power.is_pressed or record.is_pressed:
            raise RuntimeError('Button stuck LOW at startup; release/check wiring')
        for name, pin in [('green', 27), ('white', 22), ('yellow', 23), ('red', 24)]:
            leds[name] = LED(pin, initial_value=False)
        leds['red'].on()
        power.when_held = power_held
        record.when_pressed = record_pressed
        status('yellow')
        try:
            play_tone(STARTUP_BEEP_SECONDS)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f'Startup sound failed: {exc}', flush=True)
            flash_error()
            status('yellow')
        start = time.perf_counter()
        print('Loading CNN...', flush=True)
        cnn = make_onnx_runner(BASE / 'pi_deploy/cnn_fp32.onnx', threads=THREADS)
        print('Loading Whisper...', flush=True)
        whisper = WhisperModel(str(BASE / 'whisper_original_int8'), device='cpu',
                               compute_type='int8', cpu_threads=THREADS,
                               local_files_only=True)
        print('Loading Indic Chat...', flush=True)
        translator = Translator(BASE / 'indic_chat_v3_int8', threads=THREADS)
        print('Loading TTS...', flush=True)
        from tts_infer import synthesize
        print(f'Core models loaded in {time.perf_counter()-start:.2f} s (TTS loads on first use)', flush=True)
        health()
        with TemporaryDirectory(prefix='vaani_gpio_') as folder:
            raw = Path(folder) / 'recording.wav'
            speech = Path(folder) / 'speech.wav'
            playback = Path(folder) / 'playback.wav'
            while not stop.is_set():
                try:
                    request.clear()
                    status('green')
                    ready.set()
                    print('\nVAANI GO READY - press recording button', flush=True)
                    while not stop.is_set() and not request.wait(0.1):
                        pass
                    ready.clear()
                    if stop.is_set():
                        break
                    status('white')
                    raw.unlink(missing_ok=True)
                    print(f'Speak now ({SECONDS} seconds)...', flush=True)
                    result = subprocess.run([
                        'timeout', '-s', 'INT', '-k', '3s', f'{SECONDS}s',
                        'pw-record', '--rate=16000', '--channels=1',
                        '--format=s16', str(raw)
                    ])
                    if stop.is_set():
                        break
                    if result.returncode not in (0, 124) or not raw.exists():
                        raise RuntimeError(f'Recording failed: {result.returncode}')
                    audio, sr = sf.read(raw, dtype='float32')
                    if sr != 16000 or audio.ndim != 1 or len(audio) == 0:
                        raise ValueError('Expected nonempty 16 kHz mono recording')
                    status('yellow')
                    start = time.perf_counter()
                    audio, _ = denoise(audio, cnn)
                    t1 = time.perf_counter()
                    if stop.is_set():
                        break
                    print(f'CNN: {t1-start:.2f} s\nTranscribing...', flush=True)
                    segments, _ = whisper.transcribe(
                        np.ascontiguousarray(audio, dtype=np.float32),
                        language='pa', task='transcribe', beam_size=1,
                        temperature=0.0, without_timestamps=True,
                        condition_on_previous_text=False)
                    text = ' '.join(s.text.strip() for s in segments).strip()
                    t2 = time.perf_counter()
                    print(f'Punglish: {text}\nWhisper: {t2-t1:.2f} s', flush=True)
                    if stop.is_set():
                        break
                    if not text:
                        raise ValueError('No speech recognized')
                    english = translator.translate(text)
                    t3 = time.perf_counter()
                    print(f'English: {english}\nTranslation: {t3-t2:.2f} s', flush=True)
                    if stop.is_set():
                        break
                    if not english.strip():
                        raise ValueError('No translation generated')
                    synthesize(english, str(speech))
                    voice, rate = sf.read(speech, dtype='float32')
                    t4 = time.perf_counter()
                    print(f'TTS: {t4-t3:.2f} s', flush=True)
                    if stop.is_set():
                        break
                    # Preserve the tested speaker startup tone.
                    t = np.arange(2 * rate, dtype=np.float64) / rate
                    beep = (0.0375 * np.sin(2*np.pi*600*t)).astype(np.float32)
                    sf.write(playback, np.concatenate((beep, voice)), rate, subtype='PCM_16')
                    print(f'Processing before playback: {t4-start:.2f} s', flush=True)
                    print('Playing English speech...', flush=True)
                    subprocess.run(['pw-play', str(playback)], check=True)
                    print(f'Total after recording incl. playback: {time.perf_counter()-start:.2f} s', flush=True)
                    health()
                except Exception as exc:
                    ready.clear()
                    print(f'Pipeline error: {exc}', flush=True)
                    flash_error()
            if stop.is_set():
                status()
                print('Release power button to finish shutdown.', flush=True)
                while power.is_pressed:
                    time.sleep(0.1)
                shutdown_requested = True
                try:
                    play_tone(SHUTDOWN_BEEP_SECONDS)
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f'Shutdown sound failed: {exc}', flush=True)
    except KeyboardInterrupt:
        print('\nStopped by terminal.', flush=True)
    except Exception:
        flash_error()
        raise
    finally:
        ready.clear()
        if power is not None:
            power.close()
        if record is not None:
            record.close()
        for led in leds.values():
            led.off()
            led.close()

    if shutdown_requested:
        if args.shutdown:
            print('Requesting safe system shutdown...', flush=True)
            subprocess.run(['sudo', '-n', '/usr/sbin/shutdown', '-h', 'now'], check=True)
        else:
            print('Power hold test passed. Red LED off; no actual shutdown (test mode).', flush=True)
    print('Vaani Go stopped.', flush=True)


if __name__ == '__main__':
    main()
