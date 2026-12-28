"""Terminal interface for the VaaniGo Raspberry Pi prototype."""
import os
import sys
import time
import subprocess
import resource
from pathlib import Path
from tempfile import TemporaryDirectory

# Keep trained models outside the source tree when running from a clone.
SCRIPT_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get('VAANIGO_HOME', SCRIPT_DIR)).expanduser().resolve()
for module_folder in ('01_Noise_Suppression', '03_Text_Translation', '04_Text_To_Speech'):
    folder = SCRIPT_DIR.parent / module_folder
    if folder.is_dir():
        sys.path.append(str(folder))
os.environ.setdefault('VAANIGO_TTS_DIR', str(BASE / 'tts_models'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from pi_infer import make_onnx_runner, denoise
from convert_indic_v3 import Translator

SECONDS = 7
THREADS = 4


def health():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"Peak process RAM: {peak:.0f} MiB")
    try:
        lines = Path('/proc/meminfo').read_text().splitlines()
        available = next(int(s.split()[1]) for s in lines if s.startswith('MemAvailable:'))
        print(f"System available RAM: {available / 1024:.0f} MiB")
        temp = Path('/sys/class/thermal/thermal_zone0/temp').read_text()
        print(f"CPU temperature: {int(temp)/1000:.1f} C")
    except (OSError, ValueError, StopIteration):
        pass


def main():
    start = time.perf_counter()
    print('Loading CNN...')
    cnn = make_onnx_runner(BASE / 'pi_deploy/cnn_fp32.onnx', threads=THREADS)
    print('Loading Whisper...')
    whisper = WhisperModel(str(BASE / 'whisper_original_int8'), device='cpu',
                           compute_type='int8', cpu_threads=THREADS,
                           local_files_only=True)
    print('Loading Indic Chat...')
    translator = Translator(BASE / 'indic_chat_v3_int8', threads=THREADS)
    print('Loading TTS...')
    from tts_infer import synthesize

    print(f'\nCore models loaded in {time.perf_counter()-start:.2f} s (TTS loads on first use)')
    health()
    print('\nVAANI GO READY')

    with TemporaryDirectory(prefix='vaani_') as folder:
        raw = Path(folder) / 'recording.wav'
        speech = Path(folder) / 'speech.wav'
        playback = Path(folder) / 'playback.wav'
        while True:
            try:
                if input('\nPress Enter to record or q to quit: ').strip().lower() == 'q':
                    break
                raw.unlink(missing_ok=True)
                print(f'Speak now ({SECONDS} seconds)...', flush=True)
                result = subprocess.run([
                    'timeout', '-s', 'INT', '-k', '3s', f'{SECONDS}s',
                    'pw-record', '--rate=16000', '--channels=1',
                    '--format=s16', str(raw)
                ])
                if result.returncode not in (0, 124) or not raw.exists():
                    raise RuntimeError(f'Recording failed: {result.returncode}')
                audio, sr = sf.read(raw, dtype='float32')
                if sr != 16000 or audio.ndim != 1 or len(audio) == 0:
                    raise ValueError('Expected nonempty 16 kHz mono recording')

                start = time.perf_counter()
                audio, _ = denoise(audio, cnn)
                t1 = time.perf_counter()
                print(f'CNN: {t1-start:.2f} s\nTranscribing...', flush=True)
                segments, _ = whisper.transcribe(
                    np.ascontiguousarray(audio, dtype=np.float32),
                    language='pa', task='transcribe', beam_size=1,
                    temperature=0.0, without_timestamps=True,
                    condition_on_previous_text=False)
                text = ' '.join(s.text.strip() for s in segments).strip()
                t2 = time.perf_counter()
                print(f'Punglish: {text}\nWhisper: {t2-t1:.2f} s')
                if not text:
                    print('No speech recognized. Try again.')
                    continue
                english = translator.translate(text)
                t3 = time.perf_counter()
                print(f'English: {english}\nTranslation: {t3-t2:.2f} s')
                if not english.strip():
                    print('No translation generated. Try again.')
                    continue
                synthesize(english, str(speech))
                voice, rate = sf.read(speech, dtype='float32')
                t4 = time.perf_counter()
                print(f'TTS: {t4-t3:.2f} s')
                # Match the tested 600 Hz, 2 s FFmpeg startup tone.
                t = np.arange(2 * rate, dtype=np.float64) / rate
                beep = (0.0375 * np.sin(2*np.pi*600*t)).astype(np.float32)
                sf.write(playback, np.concatenate((beep, voice)), rate, subtype='PCM_16')
                print(f'Processing before playback: {t4-start:.2f} s')
                print('Playing English speech...', flush=True)
                subprocess.run(['pw-play', str(playback)], check=True)
                print(f'Total after recording incl. playback: {time.perf_counter()-start:.2f} s')
                health()
            except (KeyboardInterrupt, EOFError):
                break
            except Exception as exc:
                print(f'Pipeline error: {exc}')
                print('Try again or press q to quit.')
    print('Vaani Go stopped.')


if __name__ == '__main__':
    main()
