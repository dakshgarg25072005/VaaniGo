# System integration on Raspberry Pi 4

VaaniGo is a working Punglish-to-English speech translation prototype. The Raspberry Pi 4 Model B (4 GB) runs speech enhancement, recognition, translation and speech synthesis locally. After the initial setup, the two-button interface can record, translate and speak without a laptop, Wi-Fi or an internet translation service.

<p align="center">
  <img src="model.webp" width="800" alt="VaaniGo final hardware prototype">
</p>

## Implemented pipeline

| Stage | Deployed component |
| --- | --- |
| Capture | Seven-second mono recording at 16 kHz via PipeWire |
| Noise suppression | [Compact spectrogram CNN](../01_Noise_Suppression/) with FP32 ONNX inference |
| Speech recognition | [Original fine-tuned Punglish Whisper Small](../02_Speech_Recognition/) with CTranslate2 INT8 |
| English translation | [Indic Chat V3](../03_Text_Translation/) with CTranslate2 INT8 |
| Speech synthesis | [FastSpeech 2 and HiFi-GAN](../04_Text_To_Speech/) with ONNX Runtime |
| Playback | Mono 22,050 Hz WAV through the Bluetooth speaker |

The original Punglish recogniser was selected after live tests. The separately reported Whisper retraining metrics do not describe that exact checkpoint. The LJSpeech voice is pretrained and required no additional training.

## Measured prototype performance

![Recorded per-stage elapsed times for the terminal and button trials](integration_latency.png)

During the 5 December 2026 demonstration, two integrated trials produced the following results.

| | Terminal run | Recording button run |
| --- | --- | --- |
| Roman-script transcript | tu ki kar reha han | capstone da project finally khattam ohgaia |
| Spoken English | What are you doing? | The capstone project finally ended. |
| Processing after recording | 17.07 s | 23.20 s |
| Complete capture-to-playback time | approx. 27.27 s | approx. 34.88 s |
| Peak process memory | 1,767 MiB | 1,707 MiB |
| CPU temperature after playback | 38.9 °C | 38.5 °C |

See [the recorded measurements](integration_timings.csv). These are individual trials of two different utterances from the capstone report. They measure elapsed time and resource use. Total elapsed time includes recording, processing, Bluetooth wake tone and speech playback. The two-second tone resolved a missing-first-word problem during the original playback trials.

## Files and controls

- `vaani_go.py` is the keyboard-based end-to-end program.
- `vaani_standalone_v2.py` is the final implementation with GPIO buttons, LEDs, tones and safe shutdown, adapted for the repository layout.
- [Hardware and pin assignments](hardware.md) explains the wiring and use of each indicator.
- `connect_audio.py`, `audio.env.example` and `vaani-go.service` provide a boot-service setup for a fresh installation.

The existing Pi installation was tested with Wi-Fi and the laptop disconnected. The repository version preserves the original pipeline with portable model paths and the compatible TTS helper. The service and audio reconnection files are reusable templates based on the recorded deployment. Physical hardware and systemd startup testing of this repository version remain to be done.

## Run from the repository

These steps target a fresh 64-bit Raspberry Pi OS installation. If the working prototype is already configured, keep its environment, weights and service in place and use a separate clone to review the code.

Start with the source repository at `~/VaaniGo`. On the Pi, set up the required local packages and Python environment.

```bash
cd ~/VaaniGo
sudo apt update
sudo apt install python3-venv python3-gpiozero python3-lgpio pipewire pipewire-bin wireplumber libspa-0.2-bluetooth bluez
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r 05_System_Integration/requirements_integration_pi.txt
```

The trained CNN, original Whisper and V3 Indic Chat weights must be supplied separately. The repository excludes large checkpoints and private training data. A complete local model directory looks like this.

```text
~/vaani_go/
  pi_deploy/
    cnn_fp32.onnx
  whisper_original_int8/
    model.bin
    config.json
    tokenizer.json
    vocabulary.json
    ...other exported files
  indic_chat_v3_int8/
    model.bin
    config.json
    sentencepiece.bpe.model
    native_tokenizer.json
    ...other exported files
  tts_models/
    fastspeech2_ljspeech_onnx_1.1.0/
    hifigan_ljspeech_onnx_1.1.0/
    nltk_data/
```

Use the complete model directories from the original exports, including their vocabulary and tokenizer resources. The model directory names match the final deployment. For a fresh English voice, follow the [TTS setup](../04_Text_To_Speech/) and run `python 04_Text_To_Speech/prepare_tts.py --dest "$HOME/vaani_go/tts_models"` only if that destination does not already exist. If the device has local NLTK resources outside the model directory, they can be used as documented in the TTS module.

```bash
export VAANIGO_HOME="$HOME/vaani_go"
export VAANIGO_TTS_DIR="$VAANIGO_HOME/tts_models"
python 05_System_Integration/vaani_go.py
```

With a paired and selected speaker and the microphone configured as the default input, press Enter, speak while recording and wait for English playback. Type `q` to exit. Core models stay loaded while the program is running. The repository TTS helper loads its models once on first use.

## Offline control and startup

Complete the [GPIO wiring](hardware.md) with power disconnected. Configure audio once using the Pi account that will run the program.

```bash
bluetoothctl
# In bluetoothctl: power on, scan on, pair, trust and connect
# the actual Bluetooth speaker using its MAC address.
# Type quit when done.
wpctl status -n
```

Use `wpctl set-default ID` for the USB microphone source and Bluetooth speaker sink IDs shown on your device. The microphone must be a source, and the speaker must be a sink. Test them before launching the full application. A short press while the green LED is lit starts a new recording. Test the hardware without initiating OS shutdown first.

```bash
python 05_System_Integration/vaani_standalone_v2.py
```

In this manual test mode, holding the power button for three seconds stops the application after the tone. Once it passes, the `--shutdown` option enables actual OS shutdown. For automatic startup, the supplied user-service template uses that option and reconnects the configured speaker before starting the application.

For the final service, create a local audio configuration:

```bash
mkdir -p ~/.config/vaanigo ~/.config/systemd/user
cp 05_System_Integration/audio.env.example ~/.config/vaanigo/audio.env
nano ~/.config/vaanigo/audio.env
```

Set `VAANIGO_SPEAKER_MAC` to the paired speaker's real Bluetooth address and `VAANIGO_MIC_NODE` to the exact USB input node name shown by `wpctl status -n`. Keep this device-specific file outside Git. The reconnection helper finds those nodes again after boot even if their numeric IDs change.

The service assumes a clone at `~/VaaniGo`, its environment at `~/VaaniGo/.venv` and the models at `~/vaani_go`. Edit the unit paths if you chose other locations. Its shutdown command is `sudo -n /usr/sbin/shutdown -h now`. If the Pi account lacks permission for that exact command, grant only that command through `sudo visudo -f /etc/sudoers.d/vaanigo`. Replace USERNAME with your Pi account name in the following entry.

```sudoers
USERNAME ALL=(root) NOPASSWD: /usr/sbin/shutdown -h now
```

For a new installation, copy and enable the service as the Pi user. Do not replace the original prototype service or start a second copy while it is running.

```bash
cp 05_System_Integration/vaani-go.service ~/.config/systemd/user/
sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now vaani-go.service
systemctl --user status vaani-go.service
```

If startup fails, inspect `journalctl --user -u vaani-go.service -n 60`. Confirm the speaker is powered, paired and trusted, the microphone appears in PipeWire and the user has audio and GPIO permissions. On a headless Pi make sure the WirePlumber user session can access Bluetooth audio. To use the terminal test while the service is enabled, stop the service first using `systemctl --user stop vaani-go.service`.

## Checks and limitations

Run `python -m unittest discover -s 05_System_Integration -p "test_integration.py" -v` from the repository root. These tests exercise the terminal flow, button flow, audio format, tone handling and sink/source selection using simulated models, buttons and playback. The tests do not need a microphone, model weights or Pi.

The prototype handles one short utterance at a time and translates into English. Whisper dominates the observed processing time. The next evaluation should use held-out speakers, repeated trials, different noise levels and a direct comparison of the final recogniser with other checkpoints.

Temporary recordings and playback files are removed on normal exit. The program prints intermediate transcripts and translations for development, so a deployed systemd service may retain them in its local journal. Avoid recording sensitive conversations with the prototype.

Further improvements include silence-based recording, faster recognition and enclosure design.
