"""Dataset validation, split alignment and audio processing for Roman Punjabi ASR."""
from __future__ import annotations
import csv
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SR = 16000
MAX_SECONDS = 30


def normalize(text):
    text = unicodedata.normalize('NFKC', str(text)).casefold()
    text = ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text)
    return ' '.join(text.split())


def path_for(value, root):
    value = str(value).strip()
    if not value:
        raise ValueError('Empty audio path')
    p = Path(value)
    if not p.is_absolute():
        p = Path(root) / p
    return str(p.resolve())


def key(path):
    return os.path.normcase(os.path.realpath(path))


def read_csv(path, columns):
    with open(path, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: expected {columns}, found {reader.fieldnames}')
        rows = list(reader)
    if not rows:
        raise ValueError(f'Empty CSV: {path}')
    return rows


def source(path):
    return 'own' if Path(path).name.lower().startswith('own_') else 'common_voice'


def read_clean(path, root):
    result = {}
    for i, row in enumerate(read_csv(path, ['audio', 'text']), 2):
        audio = path_for(row['audio'] or '', root)
        text = normalize(row['text'] or '')
        if not text or not re.fullmatch(r'[a-z0-9 ]+', text):
            raise ValueError(f'{path}, line {i}: expected nonempty Roman-script transcript; got {text!r}')
        k = key(audio)
        if k in result:
            raise ValueError(f'{path}, line {i}: duplicate recording {audio}')
        result[k] = dict(audio=audio, text=text, clean_audio=audio, source=source(audio),
                         condition='clean', noise_db='', noise_type='')
    return result


def read_pairs(path, root, clean):
    result = defaultdict(list)
    seen = set()
    for row in read_csv(path, ['noisy_audio','clean_audio']):
        noisy = path_for(row['noisy_audio'] or '', root)
        original = path_for(row['clean_audio'] or '', root)
        k = key(original)
        if k not in clean:
            raise ValueError(f'{path}: unknown clean recording {original}; verify split')
        nk = key(noisy)
        if nk in seen or nk in clean:
            raise ValueError(f'{path}: reused noisy file or noisy=clean: {noisy}')
        seen.add(nk)
        name = Path(noisy).stem
        match = re.search(r'_(\d+)db(?:_|$)', name, re.I)
        prefix = Path(original).stem + '_'
        noise = name[len(prefix):match.start()] if match and name.casefold().startswith(prefix.casefold()) else ''
        result[k].append(dict(clean[k], audio=noisy, condition='noisy',
                              noise_db=int(match.group(1)) if match else '', noise_type=noise))
    missing = set(clean) - set(result)
    if missing:
        raise ValueError(f'{path}: {len(missing)} clean clips have no paired noisy audio')
    return result


def check_overlap(train, test):
    if set(train) & set(test):
        raise ValueError('Train/test audio path overlap')
    common = {r['text'] for r in train.values()} & {r['text'] for r in test.values()}
    if common:
        print(f'WARNING: {len(common)} repeated normalized transcripts across train/test (not necessarily audio leakage).')


def split_keys(clean, fraction, seed, cnn_val=None, root=None):
    keys = sorted(clean)
    if len(keys) < 2:
        raise ValueError('Need at least 2 clean recordings')
    if cnn_val:
        val = {key(path_for(r['clean_audio'] or '', root)) for r in read_csv(cnn_val, ['clean_audio'])}
        if not val or not val < set(keys):
            raise ValueError('CNN validation split must be a nonempty proper subset of Whisper train.csv')
        return [k for k in keys if k not in val], [k for k in keys if k in val]
    # Keep repeated normalized transcripts together across train and validation.
    groups = defaultdict(list)
    for k in keys:
        groups[clean[k]['text']].append(k)
    gs = sorted(groups)
    if len(gs) < 2:
        raise ValueError('Need at least two distinct transcripts')
    random.Random(seed).shuffle(gs)
    target = max(1, round(len(keys)*fraction))
    val = []
    for g in gs[:-1]:
        val += groups[g]
        if len(val) >= target:
            break
    v = set(val)
    return [k for k in keys if k not in v], sorted(v)


def examples(keys, clean, pairs, per_clean, seed, cnn):
    rng = random.Random(seed)
    rows = []
    for k in sorted(keys):
        rows.append(dict(clean[k]))
        if pairs is None:
            continue
        variants = sorted(pairs[k], key=lambda r: r['audio'])
        # Fixed reproducible selection; 0 means all variants.
        if per_clean and len(variants) > per_clean:
            variants = rng.sample(variants, per_clean)
        for row in variants:
            rows.append(dict(row))
            if cnn:
                rows.append(dict(row, condition='denoised'))
    return rows


def check_files(rows, audio_check=False):
    paths = sorted({r['audio'] for r in rows})
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing files. First examples: {missing[:4]}')
    if audio_check:
        import soundfile as sf
        bad = []
        for path in paths:
            info = sf.info(path)
            if not 0 < info.duration <= MAX_SECONDS:
                bad.append((path, info.duration))
        if bad:
            raise ValueError(f'{len(bad)} clips empty or over 30s; segment with matching transcript first: {bad[:4]}')
    return len(paths)


def write_rows(path, rows):
    if not rows:
        return
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def describe(name, rows):
    print(f'{name}: {len(rows)} examples | {len({r["clean_audio"] for r in rows})} clean recordings | {dict(Counter(r["condition"] for r in rows))}')


def make_runner(model_path, threads):
    if not model_path:
        return None
    from pi_infer import check_config, make_onnx_runner
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    check_config(model_path.parent / 'deploy_config.json')
    return make_onnx_runner(model_path, threads)


def load_wave(row, runner=None):
    import numpy as np
    from pi_infer import read_audio, denoise
    wave = read_audio(row['audio'])
    if len(wave) > SR * MAX_SECONDS:
        raise ValueError(f'Audio exceeds Whisper 30s input: {row["audio"]}')
    if not np.isfinite(wave).all() or not np.any(wave):
        raise ValueError(f'Invalid or silent audio: {row["audio"]}')
    if row['condition'] == 'denoised':
        if runner is None:
            raise ValueError('CNN runner required for denoised examples')
        wave, _ = denoise(wave, runner)
    return wave


def score(refs, preds):
    import jiwer
    refs, preds = list(map(normalize, refs)), list(map(normalize, preds))
    if not refs or len(refs) != len(preds) or any(not r for r in refs):
        raise ValueError('Invalid references/predictions for scoring')
    return dict(wer=100*jiwer.wer(refs, preds), cer=100*jiwer.cer(refs, preds),
                sentence_accuracy=100*sum(a == b for a,b in zip(refs,preds))/len(refs))
