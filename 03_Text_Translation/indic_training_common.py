"""Shared normalization, metrics and deterministic inference."""
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

BASE_MODEL = 'altslate/indic-chat-mt-small'
SRC_LANG = 'pa'
TGT_LANG = 'en'
MAX_SOURCE = 128
MAX_TARGET = 128
ROOT = Path(__file__).resolve().parent


def normalize_source(text):
    text = unicodedata.normalize('NFKC', str(text)).casefold()
    return ' '.join(re.sub(r'[^\w\s]', ' ', text).split())


def normalize_target(text):
    text = unicodedata.normalize('NFKC', str(text)).casefold()
    return ' '.join(re.sub(r'[^\w\s]', ' ', text).split())


def load_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty dataset: {path}')
    seen = set()
    for r in rows:
        if not {'source','target','block','origin'} <= r.keys():
            raise ValueError(f'Unexpected columns: {path}')
        key = normalize_source(r['source'])
        if not key or not normalize_target(r['target']) or key in seen:
            raise ValueError(f'Empty or duplicate source: {path}: {key}')
        seen.add(key)
    return rows


def near(a, b):
    if a == b:
        return True
    w, v = a.split(), b.split()
    if min(len(w), len(v)) < 3:
        return False
    if len(w) == len(v):
        return (sum(x != y for x, y in zip(w,v)) <= 1 or
                bool({tuple(w[:i]+w[i+1:]) for i in range(len(w))} &
                     {tuple(v[:i]+v[i+1:]) for i in range(len(v))}))
    if len(w) < len(v):
        w, v = v, w
    return len(w) == len(v)+1 and any(w[:i]+w[i+1:] == v for i in range(len(w)))


def check_separation(train, val, test):
    groups = [[normalize_source(r['source']) for r in group] for group in (train,val,test)]
    for i,j in [(0,1),(0,2),(1,2)]:
        for a in groups[i]:
            if any(near(a,b) for b in groups[j]):
                raise ValueError(f'Potential leakage between splits {i},{j}: {a}')
    print('Exact / one-word-edit / deletion-signature split checks passed (not a semantic guarantee).')


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows to save')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def score(preds, refs):
    import sacrebleu
    import jiwer
    if len(preds)!=len(refs) or not refs:
        raise ValueError('Prediction/reference size mismatch')
    # Primary metrics match test_indic_chat_v3.py: case-sensitive corpus metrics,
    # exact match ignores case and whitespace only (not punctuation).
    preds=[s.strip() for s in preds]; refs=[s.strip() for s in refs]
    p=[' '.join(s.casefold().split()) for s in preds]; r=[' '.join(s.casefold().split()) for s in refs]
    return dict(bleu=sacrebleu.corpus_bleu(preds,[refs]).score,
                chrf=sacrebleu.corpus_chrf(preds,[refs]).score,
                chrf_plus=sacrebleu.corpus_chrf(preds,[refs],word_order=2).score,
                exact_percent=100*sum(a==b for a,b in zip(p,r))/len(r),
                wer_percent=100*jiwer.wer(r,p),cer_percent=100*jiwer.cer(r,p),sentences=len(r))


def grouped_scores(rows,preds):
    result={}
    for block in sorted({r['block'] for r in rows}):
        idx=[i for i,r in enumerate(rows) if r['block']==block]
        result[block]=score([preds[i] for i in idx],[rows[i]['target'] for i in idx])
    return result


def translate(model, tokenizer, texts, batch_size=2, beams=4):
    import torch
    device=next(model.parameters()).device
    lang=tokenizer.get_lang_id(TGT_LANG)
    if lang == tokenizer.unk_token_id:
        raise ValueError('English language tag missing')
    model.eval(); result=[]
    for i in range(0,len(texts),batch_size):
        batch=tokenizer([t.strip() for t in texts[i:i+batch_size]],padding=True,
                        truncation=False,return_tensors='pt')
        if batch['input_ids'].shape[1]>MAX_SOURCE:
            raise ValueError(f'Input exceeds {MAX_SOURCE} tokens; split into sentences first.')
        batch={k:v.to(device) for k,v in batch.items()}
        with torch.inference_mode():
            ids=model.generate(**batch,forced_bos_token_id=lang,max_new_tokens=MAX_TARGET,
                               num_beams=beams,do_sample=False,use_cache=True)
        result.extend(tokenizer.batch_decode(ids,skip_special_tokens=True))
    return [s.strip() for s in result]


def report(rows,preds,out,prefix,include_overall=False):
    metrics=grouped_scores(rows,preds)
    if include_overall:
        metrics['overall']=score(preds,[r['target'] for r in rows])
    write_json(out/f'{prefix}_metrics.json',metrics)
    write_csv(out/f'{prefix}_predictions.csv',[{**r,'prediction':p} for r,p in zip(rows,preds)])
    for block, s in metrics.items():
        print(f"{block:14s}: n={s['sentences']} | chrF={s['chrf']:.2f} | BLEU={s['bleu']:.2f} | exact={s['exact_percent']:.2f}%")
    return metrics


def load_tokenizer(model_id):
    """Native SentencePiece, preserving special-token IDs; never read tokenizer.json."""
    from transformers import M2M100Tokenizer
    from huggingface_hub import hf_hub_download
    local = Path(model_id)
    cfg_path = local / 'tokenizer_config.json' if local.is_dir() else Path(hf_hub_download(model_id, 'tokenizer_config.json'))
    cfg=json.loads(cfg_path.read_text(encoding='utf-8'))
    kwargs={'src_lang':SRC_LANG,'tgt_lang':TGT_LANG}
    extra=cfg.get('extra_special_tokens')
    if isinstance(extra,list):
        tokens=list(cfg.get('additional_special_tokens') or [])
        def content(t): return t.get('content') if isinstance(t,dict) else str(t)
        known={content(t) for t in tokens}
        for t in extra:
            value=content(t)
            if not isinstance(value,str): raise ValueError(f'Unexpected token: {t!r}')
            if value not in known: tokens.append(t); known.add(value)
        kwargs.update(extra_special_tokens={},additional_special_tokens=tokens)
        print('Applied tokenizer compatibility fix')
    tok=M2M100Tokenizer.from_pretrained(model_id,**kwargs)
    for lang, expected in [(SRC_LANG,128072),(TGT_LANG,128022)]:
        if tok.get_lang_id(lang)!=expected or tok.convert_tokens_to_ids(tok.get_lang_token(lang))!=expected:
            raise ValueError(f'Unexpected language token: {lang}')
    return tok
