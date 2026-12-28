"""Reconnect the paired speaker and select the saved microphone at boot."""
import json
import os
import re
import subprocess
import time


def select_nodes(objects, mac, mic_name):
    """Return (sink ID, source ID) from the current PipeWire objects."""
    speaker = mac.upper()
    prefix = "bluez_output." + speaker.replace(":", "_").lower() + "."
    sinks, sources = [], []
    for obj in objects:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        props = obj.get("info", {}).get("props", {})
        name = props.get("node.name", "")
        kind = props.get("media.class")
        if kind == "Audio/Sink" and (
            name.lower().startswith(prefix)
            or str(props.get("api.bluez5.address", "")).upper() == speaker
        ):
            sinks.append(obj["id"])
        elif kind == "Audio/Source" and name == mic_name:
            sources.append(obj["id"])
    return (sinks[0] if sinks else None, sources[0] if sources else None)


def choose_audio(mac, mic_name):
    if not re.fullmatch(r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}", mac):
        raise ValueError("Set VAANIGO_SPEAKER_MAC in audio.env to the paired speaker address.")
    if not mic_name or mic_name == "REPLACE_WITH_USB_MIC_NODE_NAME":
        raise ValueError("Set VAANIGO_MIC_NODE in audio.env to the USB microphone node name.")
    for attempt in range(6):
        print(f"Checking audio devices ({attempt + 1}/6)...", flush=True)
        # A speaker that is already connected may report a nonzero status.
        # Check for its playable PipeWire sink before deciding if setup succeeded.
        try:
            subprocess.run(["bluetoothctl", "--timeout", "10", "connect", mac],
                           check=False, timeout=12)
        except subprocess.TimeoutExpired:
            pass
        try:
            nodes = json.loads(subprocess.check_output(["pw-dump"], timeout=5))
            sink, source = select_nodes(nodes, mac, mic_name)
            if sink is not None and source is not None:
                for node in (sink, source):
                    subprocess.run(["wpctl", "set-default", str(node)], check=True, timeout=5)
                print("Bluetooth speaker and USB microphone selected.", flush=True)
                return
        except (subprocess.SubprocessError, json.JSONDecodeError):
            pass
        time.sleep(2)
    raise RuntimeError("Audio devices not ready. Turn on the paired speaker and check the microphone.")


if __name__ == "__main__":
    try:
        choose_audio(os.getenv("VAANIGO_SPEAKER_MAC", ""), os.getenv("VAANIGO_MIC_NODE", ""))
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Audio setup failed. {exc}") from exc
