"""V4: LoRA fine-tuning of Whisper Small for Roman Punjabi/Punglish (clean + all noisy variants)."""
from __future__ import annotations
import argparse
import json
import os
import math
from pathlib import Path
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from whisper_data import (SR, read_clean, read_pairs, check_overlap, split_keys, examples,
                          check_files, write_rows, describe, make_runner, load_wave, score, normalize)


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-csv', default=r'C:\Dataset\train.csv')
    p.add_argument('--test-csv', default=r'C:\Dataset\test.csv')
    p.add_argument('--data-root', default=r'C:\Dataset')
    p.add_argument('--ns-train', default=r'C:\Dataset\ns_train.csv')
    p.add_argument('--cnn-val-split', default=r'C:\whisper_test\cnn_combined_half\validation_split.csv')
    p.add_argument('--cnn-fit-split', default=r'C:\whisper_test\cnn_combined_half\train_split.csv')
    p.add_argument('--cnn-model', default=r'C:\whisper_test\cnn_combined_half\pi_deploy\cnn_fp32.onnx')
    p.add_argument('--out-dir', default=r'C:\whisper_test\whisper_lora_v4')
    p.add_argument('--base-model', default='openai/whisper-small')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=2)
    p.add_argument('--val-frac', type=float, default=.1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--noise-per-clean', type=int, default=6, help='Noisy versions per training/validation clean clip; 0=all')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--precision', choices=['auto','fp32','fp16','bf16'], default='auto')
    p.add_argument('--freeze-encoder', action='store_true', help='Lower GPU memory; different experiment')
    p.add_argument('--clean-only', action='store_true')
    p.add_argument('--no-cnn', action='store_true', default=True, help='V4 uses clean + noisy only (default)')
    p.add_argument('--lora-rank', type=int, default=16)
    p.add_argument('--lora-alpha', type=int, default=32)
    p.add_argument('--lora-dropout', type=float, default=.1)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke', action='store_true', help='8 training originals, 4 validation originals, one epoch; separate output directory required')
    p.add_argument('--resume', action='store_true', help='Resume last checkpoint in same output folder with identical settings')
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.grad_accum,a.patience,a.threads) < 1 or a.noise_per_clean < 0 or not 0 < a.val_frac < 1 or a.lr <= 0:
        p.error('Invalid training settings')
    if min(a.lora_rank,a.lora_alpha)<1 or not 0 <= a.lora_dropout < 1:
        p.error('Invalid LoRA settings')
    if a.freeze_encoder:
        p.error('V4 trains attention adapters in both encoder and decoder; omit --freeze-encoder')
    if not Path(a.cnn_val_split).is_file():
        p.error('Existing CNN validation split required to preserve the earlier ASR split')
    if a.smoke:
        a.epochs = 1
        if a.out_dir == r'C:\whisper_test\whisper_lora_v4':
            a.out_dir = r'C:\whisper_test\whisper_lora_trial'
    return a


def prepare_splits(a):
    clean = read_clean(a.train_csv, a.data_root)
    test = read_clean(a.test_csv, a.data_root)
    check_overlap(clean, test)
    use_cnn = not (a.clean_only or a.no_cnn)
    # Reuse the actual CNN validation split so no ASR validation utterance was in CNN fitting.
    cnn_val = a.cnn_val_split if (use_cnn or Path(a.cnn_val_split).is_file()) else None
    fit, val = split_keys(clean, a.val_frac, a.seed, cnn_val, a.data_root)
    if use_cnn or Path(a.cnn_fit_split).is_file():
        from whisper_data import read_csv, key, path_for
        cnn_fit = {key(path_for(r['clean_audio'],a.data_root)) for r in read_csv(a.cnn_fit_split,['clean_audio'])}
        if cnn_fit != set(fit) or cnn_fit & set(test):
            raise ValueError('CNN train split does not match Whisper fit split; cannot establish held-out alignment')
    if use_cnn:
        model = Path(a.cnn_model)
        if not model.is_file() or not (model.parent/'deploy_config.json').is_file():
            raise FileNotFoundError(f'CNN ONNX model/config missing: {model}')
    pairs = None if a.clean_only else read_pairs(a.ns_train, a.data_root, clean)
    if pairs:
        from whisper_data import key
        if any(key(r['audio']) in test for variants in pairs.values() for r in variants):
            raise ValueError('Noisy training paths overlap with test audio')
    if a.smoke:
        import random
        rng = random.Random(a.seed)
        fit = rng.sample(fit, min(8,len(fit)))
        val = rng.sample(val, min(4,len(val)))
    train = examples(fit,clean,pairs,a.noise_per_clean,a.seed,use_cnn)
    valid = examples(val,clean,pairs,a.noise_per_clean,a.seed+1,use_cnn)
    describe('Training',train); describe('Validation',valid)
    print(f'Held-out test: {len(test)} clean recordings; NOT used for model selection.')
    print(f'Audio files checked: {check_files(train+valid+list(test.values()), audio_check=True)}')
    if pairs:
        print('All noisy training paths checked:',check_files([r for v in pairs.values() for r in v]))
    print('Path-based leakage checks passed; speaker IDs unavailable, speaker independence not guaranteed.')
    return train,valid,list(test.values()),use_cnn


def build_features(rows, processor, decoder_start, runner, folder):
    import numpy as np
    from torch.utils.data import Dataset
    folder.mkdir(parents=True, exist_ok=True)
    index = []
    for i,r in enumerate(rows):
        wave = load_wave(r,runner)
        encoded = processor.feature_extractor(wave,sampling_rate=SR,return_attention_mask=True,return_tensors='np')
        labels = processor.tokenizer(r['text'],add_special_tokens=True).input_ids
        if not labels or labels[0] != decoder_start:
            raise RuntimeError('Unexpected Whisper decoder prefix')
        labels = labels[1:]  # Trainer/model inserts decoder start during shift-right.
        if len(labels) >= 225:
            raise ValueError(f'Transcript too long (225-token limit): {r["audio"]}')
        feature = folder / f'{i:06d}.npz'
        np.savez(feature, input_features=encoded.input_features[0].astype('float32'),
                 attention_mask=encoded.attention_mask[0].astype('int64'), labels=np.asarray(labels,dtype='int64'))
        index.append(feature)
        if (i+1)%50==0 or i+1==len(rows): print(f'Preprocessed {i+1}/{len(rows)}: {folder.name}',flush=True)
    class Features(Dataset):
        def __len__(self): return len(index)
        def __getitem__(self,i):
            with np.load(index[i],allow_pickle=False) as f:
                return {k:f[k] for k in f.files}
    return Features()


def save_history(history, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    (out/'trainer_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    train = {}
    val = {}
    prev_step = 0
    for h in history:
        if 'loss' in h and 'epoch' in h:
            step = h.get('step',prev_step+1); weight = max(1,step-prev_step); prev_step=step
            e = max(1,math.ceil(h['epoch']-1e-6)); train.setdefault(e,[]).append((h['loss'],weight))
        if 'eval_wer' in h and 'epoch' in h:
            val[round(h['epoch'])] = h
    rows = []
    for e in sorted(val):
        t = train.get(e,[])
        h = val[e]
        rows.append(dict(epoch=e,train_loss=sum(v*w for v,w in t)/sum(w for _,w in t) if t else None,
                         val_loss=h.get('eval_loss'),val_wer=h.get('eval_wer'),val_cer=h.get('eval_cer'),
                         val_sentence_accuracy=h.get('eval_sentence_accuracy')))
    if not rows: return
    d=pd.DataFrame(rows); d.to_csv(out/'epoch_metrics.csv',index=False)
    for fname,cols,label in [('loss_graph',['train_loss','val_loss'],'Loss'),('wer_graph',['val_wer'],'WER (%)'),('cer_graph',['val_cer'],'CER (%)'),('accuracy_graph',['val_sentence_accuracy'],'Exact sentence accuracy (%)')]:
        fig,ax=plt.subplots(figsize=(9,5))
        for col in cols: ax.plot(d.epoch,d[col],marker='o',label=col.replace('_',' '))
        ax.set(xlabel='Epoch',ylabel=label,xticks=d.epoch); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out/(fname+'.png'),dpi=180); plt.close(fig)


def main():
    a=get_args(); train_rows,val_rows,test_rows,use_cnn=prepare_splits(a)
    if a.dry_run:
        print('Dry run passed. No Whisper model downloaded or trained.'); return
    import torch
    import numpy as np
    from transformers import (WhisperProcessor,WhisperForConditionalGeneration,Seq2SeqTrainingArguments,
                              Seq2SeqTrainer,EarlyStoppingCallback,TrainerCallback,set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    config_path=out/'run_config.json'; config={k:v for k,v in vars(a).items() if k not in ('resume','dry_run')}
    if a.resume:
        if not config_path.is_file() or json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Resume requires identical settings and original run_config.json')
        resume=get_last_checkpoint(str(out))
        if not resume: raise ValueError('No saved checkpoint to resume')
        # Protect against a changed split when resuming.
        from whisper_data import read_csv
        for filename, rows in [('train_manifest.csv',train_rows),('validation_manifest.csv',val_rows)]:
            stored=read_csv(out/filename,['audio','text','condition'])
            if stored != [{k:str(v) for k,v in r.items()} for r in rows]:
                raise ValueError(f'Resume refused: {filename} changed')
    else:
        if any(out.iterdir()): raise FileExistsError(f'Output folder not empty: {out}. Choose a fresh --out-dir or --resume.')
        resume=None
        config_path.write_text(json.dumps(config,indent=2),encoding='utf-8')
        write_rows(out/'train_manifest.csv',train_rows); write_rows(out/'validation_manifest.csv',val_rows); write_rows(out/'test_manifest.csv',test_rows)
    set_seed(a.seed)
    cuda=torch.cuda.is_available()
    if not cuda: print('WARNING: CPU training is very slow; CUDA recommended.')
    if cuda: torch.backends.cuda.matmul.allow_tf32=True
    bf16=cuda and torch.cuda.is_bf16_supported() and a.precision in ('auto','bf16')
    fp16=cuda and (a.precision=='fp16' or (a.precision=='auto' and not bf16))
    if a.precision=='bf16' and not bf16: raise ValueError('BF16 unavailable')
    if a.precision=='fp16' and not cuda: raise ValueError('FP16 requires CUDA')
    print('Device:',torch.cuda.get_device_name(0) if cuda else 'CPU','| precision:', 'bf16' if bf16 else 'fp16' if fp16 else 'fp32')
    processor=WhisperProcessor.from_pretrained(a.base_model,language='punjabi',task='transcribe')
    processor.tokenizer.set_prefix_tokens(language='punjabi',task='transcribe',predict_timestamps=False)
    model=WhisperForConditionalGeneration.from_pretrained(a.base_model)
    model.config.use_cache=False
    model.config.forced_decoder_ids=None
    model.generation_config.forced_decoder_ids=None
    model.generation_config.language='punjabi'; model.generation_config.task='transcribe'
    model.generation_config.return_timestamps=False
    # Retain standard Whisper token suppression (do not clear it globally).
    # Generic PEFT wrapper forwards Whisper input_features unchanged.
    # Do not use the text-only SEQ_2_SEQ_LM wrapper for this audio model.
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    import copy
    model=get_peft_model(model,LoraConfig(r=a.lora_rank,lora_alpha=a.lora_alpha,
        lora_dropout=a.lora_dropout,target_modules=['q_proj','v_proj'],bias='none'))
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    total=sum(p.numel() for p in model.parameters())
    if not trainable or any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):
        raise RuntimeError('Expected only LoRA parameters to be trainable')
    print(f'LoRA trainable: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)')
    (out/'parameter_counts.json').write_text(json.dumps({'trainable':trainable,'total_with_adapters':total,'percent_trainable':100*trainable/total},indent=2),encoding='utf-8')
    runner=make_runner(a.cnn_model,a.threads) if use_cnn else None
    train_ds=build_features(train_rows,processor,model.config.decoder_start_token_id,runner,out/'features'/'train')
    val_ds=build_features(val_rows,processor,model.config.decoder_start_token_id,runner,out/'features'/'validation')
    del runner
    def collate(items):
        features=torch.tensor(np.stack([i['input_features'] for i in items]),dtype=torch.float32)
        attention=torch.tensor(np.stack([i['attention_mask'] for i in items]),dtype=torch.long)
        labels=processor.tokenizer.pad([{'input_ids':i['labels'].tolist()} for i in items],return_tensors='pt')
        return dict(input_features=features,attention_mask=attention,labels=labels.input_ids.masked_fill(labels.attention_mask.ne(1),-100))
    def metrics(p):
        pred=p.predictions[0] if isinstance(p.predictions,tuple) else p.predictions
        labels=np.where(p.label_ids==-100,processor.tokenizer.pad_token_id,p.label_ids)
        pred=np.where(pred<0,processor.tokenizer.pad_token_id,pred)
        return score(processor.batch_decode(labels,skip_special_tokens=True),processor.batch_decode(pred,skip_special_tokens=True))
    class HistoryCallback(TrainerCallback):
        def on_evaluate(self,args,state,control,**kwargs):
            save_history(state.log_history,out)
    args=Seq2SeqTrainingArguments(output_dir=str(out),per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=1,gradient_accumulation_steps=a.grad_accum,num_train_epochs=a.epochs,
        learning_rate=a.lr,weight_decay=.01,warmup_ratio=.05,lr_scheduler_type='linear',
        eval_strategy='epoch',save_strategy='epoch',logging_strategy='steps',logging_steps=10,
        logging_first_step=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        bf16=bf16,fp16=fp16,optim='adamw_torch',max_grad_norm=1.0,remove_unused_columns=False,
        predict_with_generate=True,generation_max_length=225,generation_num_beams=1,eval_accumulation_steps=8,
        save_total_limit=2,load_best_model_at_end=True,metric_for_best_model='wer',greater_is_better=False,
        report_to='none',dataloader_num_workers=0,seed=a.seed,data_seed=a.seed,label_names=['labels'],restore_callback_states_from_checkpoint=True)
    trainer=Seq2SeqTrainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,
        data_collator=collate,compute_metrics=metrics,processing_class=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience),HistoryCallback()])
    trainer.train(resume_from_checkpoint=resume)
    # Verify the restored adapter is exactly the checkpoint selected by WER.
    from safetensors.torch import load_file
    selected=Path(trainer.state.best_model_checkpoint)/'adapter_model.safetensors'
    expected=load_file(str(selected),device='cpu')
    actual=get_peft_model_state_dict(trainer.model)
    if set(expected)!=set(actual) or any(not torch.equal(v,actual[k].detach().cpu().to(v.dtype)) for k,v in expected.items()):
        raise RuntimeError('Best adapter restoration verification failed; checkpoint retained for recovery')
    print('Best adapter restoration verified:',selected)
    save_history(trainer.state.log_history,out)
    trainer.model.config.use_cache=True
    trainer.model.gradient_checkpointing_disable()
    adapter=out/'best_adapter'; trainer.save_model(str(adapter)); processor.save_pretrained(adapter)
    generation_config=copy.deepcopy(trainer.model.generation_config)
    result=trainer.predict(val_ds,metric_key_prefix='validation',max_length=225,num_beams=1)
    predictions=result.predictions[0] if isinstance(result.predictions,tuple) else result.predictions
    predictions=np.where(predictions<0,processor.tokenizer.pad_token_id,predictions)
    decoded=processor.batch_decode(predictions,skip_special_tokens=True)
    detail=[dict(r,prediction=p,normalized_prediction=normalize(p)) for r,p in zip(val_rows,decoded)]
    write_rows(out/'validation_predictions.csv',detail)
    summaries={c:score([r['text'] for r in detail if r['condition']==c],[r['prediction'] for r in detail if r['condition']==c]) for c in sorted({r['condition'] for r in detail})}
    (out/'validation_metrics.json').write_text(json.dumps({'best_checkpoint':trainer.state.best_model_checkpoint,'overall':result.metrics,'by_condition':summaries},indent=2),encoding='utf-8')
    # Reload the selected adapter on a fresh FP32 CPU base and merge it for
    # compatibility with evaluate_whisper.py and future deployment.
    final=out/'best_model'
    torch.set_num_threads(a.threads)
    base=WhisperForConditionalGeneration.from_pretrained(a.base_model,torch_dtype=torch.float32)
    merged=PeftModel.from_pretrained(base,str(adapter)).merge_and_unload(safe_merge=True)
    merged.config.use_cache=True
    merged.config.forced_decoder_ids=None
    merged.generation_config=generation_config
    merged.generation_config.use_cache=True
    merged.eval()
    if any('lora_' in n for n,_ in merged.named_parameters()):
        raise RuntimeError('Merge left adapter parameters in standalone model')
    # Compare exact greedy transcriptions on a small validation subset after merging.
    # BF16 evaluation vs FP32 merged evaluation can differ at near-tied logits.
    # Report differences rather than treating them as a failed merge.
    parity=[]
    with torch.inference_mode():
        for i in range(min(3,len(val_ds))):
            batch=collate([val_ds[i]])
            ids=merged.generate(input_features=batch['input_features'],attention_mask=batch['attention_mask'],
                max_length=225,num_beams=1,do_sample=False,return_timestamps=False)
            text=processor.batch_decode(ids,skip_special_tokens=True)[0]
            parity.append({'audio':val_rows[i]['audio'],'adapter_prediction':decoded[i],
                'merged_prediction':text,'normalized_match':normalize(text)==normalize(decoded[i])})
    (out/'merge_check.json').write_text(json.dumps(parity,indent=2,ensure_ascii=False),encoding='utf-8')
    merged.save_pretrained(final,safe_serialization=True); processor.save_pretrained(final)
    print('Merged model:',final,'| adapter:',adapter)
    print('Merge check:',sum(r['normalized_match'] for r in parity),'/',len(parity),'normalized predictions match')
    print('Validation results:',summaries)
    print('Test set was not transcribed. Run evaluate_whisper.py only after selecting a model.')


if __name__=='__main__': main()
