"""Convert verified V3 to CT2 INT8, validate on 166 existing validation rows.
Also usable on Pi as a standalone interactive translator with --live.
"""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'indic_chat_v3_rank32'
DEFAULT = ROOT / 'indic_chat_v3_int8'

class Translator:
    def __init__(self, model_dir=DEFAULT, threads=4):
        import ctranslate2
        import sentencepiece as spm
        path = Path(model_dir)
        self.cfg = json.loads((path / 'native_tokenizer.json').read_text(encoding='utf-8'))
        self.vocab = set(self.cfg['vocab'])
        self.special = set(self.cfg['special_tokens'])
        self.sp = spm.SentencePieceProcessor(model_file=str(path / 'sentencepiece.bpe.model'))
        self.model = ctranslate2.Translator(str(path), device='cpu', compute_type='int8', intra_threads=threads, inter_threads=1)

    def encode(self, text):
        pieces = self.sp.encode(text.strip(), out_type=str)
        return [self.cfg['pa']] + [p if p in self.vocab else self.cfg['unk'] for p in pieces] + [self.cfg['eos']]

    def decode(self, tokens):
        return self.sp.decode([p for p in tokens if p not in self.special]).strip()

    def tokens(self, texts):
        src = [self.encode(t) for t in texts]
        if any(len(s) > 128 for s in src):
            raise ValueError('Input exceeds 128 tokens; split into shorter sentences.')
        results = self.model.translate_batch(src, target_prefix=[[self.cfg['en']] for _ in src], beam_size=4,
                    max_input_length=128, max_decoding_length=128, length_penalty=self.cfg['length_penalty'])
        return [r.hypotheses[0] for r in results]

    def translate(self, text):
        return self.decode(self.tokens([text])[0]) if text.strip() else ''


def convert(dest):
    import ctranslate2
    from ctranslate2.converters import TransformersConverter
    from indic_training_common import load_rows, load_tokenizer, score, grouped_scores, write_json, write_csv
    source = RUN / 'best_model'
    rows = load_rows(RUN / 'validation_manifest.csv')
    if len(rows) != 166:
        raise RuntimeError('Expected 166 validation rows.')
    with (RUN / 'validation_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        baseline = list(csv.DictReader(f))
    if [(r['source'], r['target']) for r in rows] != [(r['source'], r['target']) for r in baseline]:
        raise RuntimeError('Validation files do not align.')
    if dest.exists():
        raise FileExistsError(f'{dest} already exists. Use a different --model directory; no overwrite.')
    tok = load_tokenizer(str(source))
    class NativeConverter(TransformersConverter):
        def load_tokenizer(self, tokenizer_class, model_name_or_path, **kwargs):
            return tok
    generation = json.loads((source / 'generation_config.json').read_text(encoding='utf-8'))
    print('CTranslate2 version:', ctranslate2.__version__, flush=True)
    print('Converting saved V3 model, not pretrained base...', flush=True)
    NativeConverter(str(source)).convert(str(dest), quantization='int8')
    shutil.copy2(source / 'sentencepiece.bpe.model', dest / 'sentencepiece.bpe.model')
    cfg = dict(vocab=list(tok.get_vocab()), special_tokens=tok.all_special_tokens,
               pa=tok.get_lang_token('pa'), en=tok.get_lang_token('en'), eos=tok.eos_token,
               unk=tok.unk_token, length_penalty=generation.get('length_penalty', 1.0))
    write_json(dest / 'native_tokenizer.json', cfg)
    translator = Translator(dest)
    texts = [r['source'] for r in rows]
    for text in texts:
        if translator.encode(text) != tok.convert_ids_to_tokens(tok.encode(text.strip())):
            raise RuntimeError(f'Tokenizer mismatch on {text!r}; do not deploy.')
    print('Source tokenizer parity: 166/166', flush=True)
    preds = []
    t0 = time.perf_counter()
    for i in range(0, len(rows), 2):
        for pieces in translator.tokens(texts[i:i+2]):
            output = translator.decode(pieces)
            expected = tok.decode(tok.convert_tokens_to_ids(pieces), skip_special_tokens=True).strip()
            if output != expected:
                raise RuntimeError(f'Decoder mismatch: {output!r} vs {expected!r}; do not deploy.')
            preds.append(output)
        if (i+2) % 20 == 0 or i+2 >= len(rows):
            print(f'Validated {len(preds)}/{len(rows)}', flush=True)
    elapsed = time.perf_counter()-t0
    def metrics(p):
        result = grouped_scores(rows,p)
        result['overall'] = score(p,[r['target'] for r in rows])
        result['macro_chrf'] = (result['original']['chrf']+result['handwritten']['chrf'])/2
        return result
    old = [r['prediction'] for r in baseline]
    a,b = metrics(old),metrics(preds)
    agreement = 100*sum(x==y for x,y in zip(old,preds))/len(rows)
    print('Metric | Verified V3 | CT2 INT8')
    for name in ('bleu','chrf','exact_percent','wer_percent','cer_percent'):
        print(f'{name} | {a["overall"][name]:.2f} | {b["overall"][name]:.2f}')
    print(f'Macro chrF | {a["macro_chrf"]:.2f} | {b["macro_chrf"]:.2f}')
    print(f'Conversational chrF | {a["handwritten"]["chrf"]:.2f} | {b["handwritten"]["chrf"]:.2f}')
    print(f'Exact prediction agreement: {agreement:.2f}%')
    # Proposed screening thresholds, not a formal accuracy guarantee.
    passed = (b['macro_chrf'] >= a['macro_chrf']-1 and b['overall']['bleu'] >= a['overall']['bleu']-1
              and b['handwritten']['chrf'] >= a['handwritten']['chrf']-1
              and b['overall']['exact_percent'] >= a['overall']['exact_percent']-2
              and b['overall']['wer_percent'] <= a['overall']['wer_percent']+2)
    write_json(dest / 'int8_validation_report.json', dict(baseline=a, int8=b, prediction_agreement_percent=agreement,
        laptop_cpu_validation_seconds=elapsed, preliminary_quality_gate=passed, ctranslate2_version=ctranslate2.__version__,
        model_bin_bytes=(dest/'model.bin').stat().st_size, note='Gate is a proposed heuristic; inspect semantic errors and test Pi. No locked-test access.'))
    write_csv(dest / 'int8_validation_predictions.csv',[dict(source=r['source'],target=r['target'],block=r['block'],baseline=x,int8=y) for r,x,y in zip(rows,old,preds)])
    print(f'Model size: {(dest/"model.bin").stat().st_size/1e6:.1f} MB')
    print('Preliminary quality gate:', 'PASS' if passed else 'FAIL - investigate before deployment')
    print('Report:', dest / 'int8_validation_report.json')
    print('No training or locked-test access.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, default=DEFAULT)
    p.add_argument('--live', action='store_true')
    args = p.parse_args()
    if not args.live:
        convert(args.model)
        return
    translator = Translator(args.model)
    while True:
        try:
            text = input('Punglish: ').strip()
            if not text:
                break
            t=time.perf_counter()
            print('English:',translator.translate(text))
            print(f'Time: {time.perf_counter()-t:.2f} s')
        except (EOFError, KeyboardInterrupt):
            break

if __name__ == '__main__':
    main()
