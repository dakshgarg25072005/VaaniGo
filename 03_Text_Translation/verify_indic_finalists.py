"""Re-evaluate saved V3/V4 merged models only; no training or locked-test access."""
import csv
import gc
import json
from pathlib import Path
import torch
from transformers import AutoModelForSeq2SeqLM
from indic_training_common import load_rows, load_tokenizer, translate, report, write_json

ROOT = Path(__file__).resolve().parent
RUNS = {'V3': ROOT / 'indic_chat_v3_rank32',
        'V4': ROOT / 'indic_chat_v4_final'}
OUT = ROOT / 'indic_finalists_verification'


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use the original BF16-capable laptop GPU.')
    if OUT.exists():
        raise FileExistsError(f'{OUT} already exists; rename it before rerunning.')
    manifests = {name: load_rows(run / 'validation_manifest.csv') for name, run in RUNS.items()}
    rows = manifests['V3']
    assert len(rows) == 166
    assert rows == manifests['V4'], 'Validation manifests differ; cannot compare fairly.'
    texts = [r['source'] for r in rows]
    for run in RUNS.values():
        if not (run / 'best_model' / 'config.json').is_file():
            raise FileNotFoundError(run / 'best_model' / 'config.json')
    OUT.mkdir()
    results = {}
    for name, run in RUNS.items():
        print(f'\n--- {name}: loading saved merged model ---', flush=True)
        path = run / 'best_model'
        cfg = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        tok = load_tokenizer(str(path))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(path), dtype=torch.bfloat16,
                                                      local_files_only=True).to('cuda').eval()
        model.config.use_cache = True
        preds = translate(model, tok, texts, batch_size=2, beams=4)
        metrics = report(rows, preds, OUT, name, True)
        macro = (metrics['original']['chrf'] + metrics['handwritten']['chrf']) / 2
        with (run / 'validation_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
            old = list(csv.DictReader(f))
        assert [(r['source'], r['target']) for r in old] == [(r['source'], r['target']) for r in rows]
        agreement = 100 * sum(p == r['prediction'] for p, r in zip(preds, old)) / len(rows)
        old_metrics = json.loads((run / 'validation_metrics.json').read_text(encoding='utf-8'))
        results[name] = {'metrics': metrics, 'macro_chrf': macro,
                         'historical_prediction_agreement_percent': agreement,
                         'historical_metrics': old_metrics,
                         'model_dir': str(path), 'training_config': cfg}
        print(f'{name}: macro chrF={macro:.3f}; agreement with saved predictions={agreement:.2f}%')
        write_json(OUT / 'finalists_report.json', results)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    print('\nModel | BLEU | Macro chrF | Exact match | WER | Reload agreement')
    for name, r in results.items():
        m = r['metrics']['overall']
        print(f"{name} | {m['bleu']:.2f} | {r['macro_chrf']:.2f} | {m['exact_percent']:.2f}% | {m['wer_percent']:.2f}% | {r['historical_prediction_agreement_percent']:.2f}%")
    print('Provisional leader by macro chrF:', max(results, key=lambda x: results[x]['macro_chrf']))
    print('Report:', OUT / 'finalists_report.json')
    print('No training, model overwrites, or locked-test evaluation performed.')


if __name__ == '__main__':
    main()
