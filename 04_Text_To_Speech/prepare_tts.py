"""One-time setup for VaaniGo's English voice. Run in a fresh directory."""
import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PADDLE = "https://paddlespeech.cdn.bcebos.com/Parakeet/released_models"
NLTK = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages"

# File digests for the specific PaddleSpeech and NLTK releases in the README.
ARCHIVES = {
    f"{PADDLE}/fastspeech2/fastspeech2_ljspeech_onnx_1.1.0.zip":
        "e9a7dc198e176ec74d3184e016b5efce21659d2ad7b07b03e69b584ab3534953",
    f"{PADDLE}/hifigan/hifigan_ljspeech_onnx_1.1.0.zip":
        "8a10387eb59c38d903f9b0e0ce1ee41922ddefbf8bdfb9faf93ce237d6d61498",
    f"{NLTK}/corpora/cmudict.zip":
        "d07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6",
    f"{NLTK}/taggers/averaged_perceptron_tagger.zip":
        "e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9",
    f"{NLTK}/taggers/averaged_perceptron_tagger_eng.zip":
        "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(dest, archives=None):
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Choose a new folder with --dest.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / "voice"
        staged.mkdir()
        (staged / ".gitignore").write_text("*\n", encoding="utf-8")
        for url, expected in ARCHIVES.items():
            name = url.rsplit("/", 1)[1]
            path = (archives or Path(temp)) / name
            print(f"Preparing {name}", flush=True)
            if archives is None:
                with urllib.request.urlopen(url, timeout=90) as source, path.open("wb") as out:
                    shutil.copyfileobj(source, out)
            if sha256(path) != expected:
                raise ValueError(f"Checksum mismatch for {name}. Check the source archive.")
            folder = staged
            if url.startswith(NLTK + "/"):
                group = url.split("/")[-2]
                folder = staged / "nltk_data" / group
                folder.mkdir(parents=True, exist_ok=True)
                # g2p-en probes these ZIPs at import time, even with extracted data.
                if name in ("cmudict.zip", "averaged_perceptron_tagger.zip"):
                    shutil.copyfile(path, folder / name)
                # NLTK uses the English JSON tagger. Leave the legacy pickle archived.
                if name == "averaged_perceptron_tagger.zip":
                    continue
            with zipfile.ZipFile(path) as archive:
                archive.extractall(folder)
        staged.rename(dest)
    print(f"Voice ready in {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Use five local ZIPs without network access")
    parser.add_argument("--dest", type=Path, default=os.environ.get(
        "VAANIGO_TTS_DIR", str(Path(__file__).resolve().parent / "tts_models")))
    args = parser.parse_args()
    try:
        prepare(args.dest.expanduser().resolve(), args.archives)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Setup failed. {exc}\n")


if __name__ == "__main__":
    main()
