"""Compare saved V3/V4 models on user-supplied conversational inputs."""
import csv
import gc
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM
from indic_training_common import load_tokenizer, translate, normalize_source, write_csv

ROOT = Path(__file__).resolve().parent
RUNS = {'V3': ROOT / 'indic_chat_v3_rank32', 'V4': ROOT / 'indic_chat_v4_final'}


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Run on the original BF16-capable laptop GPU.')
    known = set()
    for run in RUNS.values():
        if not (run / 'best_model' / 'config.json').is_file():
            raise FileNotFoundError(run / 'best_model' / 'config.json')
        for name in ('train_manifest.csv', 'validation_manifest.csv'):
            with (run / name).open(encoding='utf-8-sig', newline='') as f:
                known.update(normalize_source(row['source']) for row in csv.DictReader(f))
    texts, refs, seen = [], [], set()
    print('Enter fresh Punglish sentences or actual Whisper transcripts.')
    print('Enter an English reference before seeing model outputs. Blank source finishes input.')
    while True:
        source = input(f'\nPunglish {len(texts)+1}: ').strip()
        if not source:
            break
        key = normalize_source(source)
        if not key or key in seen or key in known:
            print('Empty, duplicate, or exact normalized train/validation match. Try a new sentence.')
            continue
        ref = input('Intended English (optional): ').strip()
        texts.append(source)
        refs.append(ref)
        seen.add(key)
    if not texts:
        print('No sentences entered.')
        return
    results = {}
    for name, run in RUNS.items():
        print(f'\nLoading {name}...', flush=True)
        path = run / 'best_model'
        tokenizer = load_tokenizer(str(path))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(path), dtype=torch.bfloat16,
                                                      local_files_only=True).to('cuda').eval()
        model.config.use_cache = True
        results[name] = translate(model, tokenizer, texts, batch_size=2, beams=4)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    rows = []
    for i, (src, ref) in enumerate(zip(texts, refs)):
        row = {'source': src, 'intended_english': ref, 'V3': results['V3'][i],
               'V4': results['V4'][i], 'human_preference': ''}
        rows.append(row)
        print(f'\n{i+1}. {src}\nExpected: {ref or "(not supplied)"}\nV3: {row["V3"]}\nV4: {row["V4"]}')
    out = ROOT / f'indic_live_comparison_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
    write_csv(out, rows)
    print(f'\nSaved: {out}')
    print('No training, model changes, or locked-test access. Exact overlap checks do not guarantee semantic independence.')


if __name__ == '__main__':
    main()
