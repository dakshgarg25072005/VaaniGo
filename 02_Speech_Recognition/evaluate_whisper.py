"""Evaluate a frozen Whisper model on clean/noisy/CNN-denoised speech. No training."""
from __future__ import annotations
import argparse
import json
import os
import random
import time
from pathlib import Path
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
from whisper_data import (SR, read_clean, read_pairs, check_overlap, examples, check_files,
                          write_rows, describe, make_runner, load_wave, score, normalize)


def load_asr(model_path, device='auto'):
    import torch
    from transformers import WhisperProcessor,WhisperForConditionalGeneration
    device='cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    processor=WhisperProcessor.from_pretrained(model_path,language='punjabi',task='transcribe')
    model=WhisperForConditionalGeneration.from_pretrained(model_path).to(device).eval()
    model.config.use_cache=True
    model.config.forced_decoder_ids=None
    model.generation_config.forced_decoder_ids=None
    model.generation_config.language='punjabi'; model.generation_config.task='transcribe'
    model.generation_config.return_timestamps=False
    return processor,model,device


def transcribe(wave, processor, model, device, beams=1):
    import torch
    if len(wave)>30*SR: raise ValueError('Clip exceeds 30s; segment first')
    inputs=processor.feature_extractor(wave,sampling_rate=SR,return_attention_mask=True,return_tensors='pt')
    inputs={k:v.to(device) for k,v in inputs.items()}
    with torch.inference_mode():
        ids=model.generate(**inputs,language='punjabi',task='transcribe',max_length=225,
                           num_beams=beams,do_sample=False,return_timestamps=False)
    return processor.batch_decode(ids,skip_special_tokens=True)[0].strip()


def summarize(rows, keys):
    from collections import defaultdict
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for group, items in sorted(groups.items(),key=lambda x:tuple(map(str,x[0]))):
        metrics=score([r['text'] for r in items],[r['prediction'] for r in items])
        audio=sum(r['duration_s'] for r in items)
        result.append(dict(zip(keys,group),clips=len(items),**metrics,
                           total_audio_s=audio,mean_processing_s=sum(r['processing_s'] for r in items)/len(items),
                           real_time_factor=sum(r['processing_s'] for r in items)/audio))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default=r'C:\whisper_test\whisper_refined_small\best_model')
    p.add_argument('--train-csv',default=r'C:\Dataset\train.csv')
    p.add_argument('--test-csv',default=r'C:\Dataset\test.csv')
    p.add_argument('--data-root',default=r'C:\Dataset')
    p.add_argument('--ns-test',default=r'C:\Dataset\ns_test.csv')
    p.add_argument('--cnn-model',default=r'C:\whisper_test\cnn_combined_half\pi_deploy\cnn_fp32.onnx')
    p.add_argument('--cnn-fit-split',default=r'C:\whisper_test\cnn_combined_half\train_split.csv')
    p.add_argument('--cnn-val-split',default=r'C:\whisper_test\cnn_combined_half\validation_split.csv')
    p.add_argument('--out-dir',default=r'C:\whisper_test\whisper_refined_evaluation')
    p.add_argument('--noise-per-clean',type=int,default=0,help='0=all noisy variants; 1=one per clean clip')
    p.add_argument('--limit-clean',type=int,default=0,help='Optional debug subset; 0=all')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--beams',type=int,default=1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--clean-only',action='store_true')
    p.add_argument('--no-cnn',action='store_true')
    a=p.parse_args()
    if a.noise_per_clean<0 or a.limit_clean<0 or min(a.threads,a.beams)<1: p.error('Invalid evaluation settings')
    train=read_clean(a.train_csv,a.data_root); test=read_clean(a.test_csv,a.data_root); check_overlap(train,test)
    use_cnn=not(a.clean_only or a.no_cnn)
    pairs=None if a.clean_only else read_pairs(a.ns_test,a.data_root,test)
    if pairs:
        from whisper_data import key
        if any(key(r['audio']) in train for variants in pairs.values() for r in variants):
            raise ValueError('Noisy test paths overlap with clean training audio')
    if use_cnn:
        from whisper_data import read_csv,key,path_for
        cnn_seen={key(path_for(r['clean_audio'],a.data_root)) for path in (a.cnn_fit_split,a.cnn_val_split) for r in read_csv(path,['clean_audio'])}
        if cnn_seen & set(test): raise ValueError('CNN fit/validation recordings overlap Whisper test')
    keys=sorted(test)
    if a.limit_clean: keys=random.Random(a.seed).sample(keys,min(a.limit_clean,len(keys)))
    rows=examples(keys,test,pairs,a.noise_per_clean,a.seed,use_cnn)
    describe('Test',rows); check_files(rows,audio_check=True)
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError(f'Output directory not empty: {out}')
    (out/'evaluation_config.json').write_text(json.dumps(vars(a),indent=2),encoding='utf-8')
    import torch
    torch.set_num_threads(a.threads)
    runner=make_runner(a.cnn_model,a.threads) if use_cnn else None
    processor,model,device=load_asr(a.model,a.device)
    # Warm-up, excluded from timings; no result used to select or change model.
    first=load_wave(rows[0],runner); transcribe(first,processor,model,device,a.beams)
    detail=[]
    for i,r in enumerate(rows,1):
        t=time.perf_counter()
        wave=load_wave(r,runner)
        pred=transcribe(wave,processor,model,device,a.beams)
        if device=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        detail.append(dict(r,prediction=pred,normalized_prediction=normalize(pred),duration_s=len(wave)/SR,
                           processing_s=elapsed,**score([r['text']],[pred])))
        if i%10==0 or i==len(rows):
            print(f'Evaluated {i}/{len(rows)}',flush=True); write_rows(out/'predictions.csv',detail)
    summaries=summarize(detail,['condition']); write_rows(out/'summary.csv',summaries)
    noisy=[r for r in detail if r['condition']!='clean']
    if noisy:
        write_rows(out/'by_noise_level.csv',summarize(noisy,['condition','noise_db']))
        write_rows(out/'by_noise_type.csv',summarize(noisy,['condition','noise_type']))
    write_rows(out/'by_source.csv',summarize(detail,['condition','source']))
    (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    for row in summaries: print(row)
    print('Metrics are corpus-level percentages; lower WER/CER is better. Timing includes file loading, optional CNN and Whisper; not model loading.')
    print('Historical test.csv was used for earlier project experiments; collect fresh unseen recordings for a final research claim.')


if __name__=='__main__': main()
