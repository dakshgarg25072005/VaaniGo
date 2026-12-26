"""Indic Chat Punglish -> English. Run --dry-run, --smoke, then full training."""
import argparse
import math
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from indic_training_common import (ROOT, BASE_MODEL, SRC_LANG, TGT_LANG, MAX_SOURCE, MAX_TARGET,
    normalize_source, load_rows, check_separation, write_json, write_csv,
    score, grouped_scores, translate, report, load_tokenizer)

os.environ['TOKENIZERS_PARALLELISM']='false'


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT)
    p.add_argument('--out-dir',type=Path,default=None)
    p.add_argument('--base-model',default=BASE_MODEL)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--grad-accum',type=int,default=8)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--rank',type=int,default=16)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--beams',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--core-only',action='store_true',help='Exclude unverified LLM extra pairs')
    p.add_argument('--skip-baseline',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--smoke',action='store_true')
    return p.parse_args()


def main():
    a=arguments()
    if min(a.epochs,a.batch_size,a.grad_accum,a.patience,a.rank,a.beams)<1 or a.lr<=0 or not 0<=a.dropout<1:
        raise ValueError('Invalid training settings')
    train=load_rows(a.data_dir/'train.csv'); val=load_rows(a.data_dir/'validation.csv'); test=load_rows(a.data_dir/'test_locked.csv')
    if a.core_only:
        train=[r for r in train if r['block']!='llm_extra']
    for name,rows in [('Train',train),('Validation',val),('Locked test',test)]:
        print(f'{name}: {len(rows)} | {dict(Counter(r["block"] for r in rows))}')
    check_separation(train,val,test)
    if a.dry_run:
        print('Dry run passed. No model loaded or test predictions generated.'); return
    if a.smoke:
        rng=random.Random(a.seed)
        train=rng.sample(train,16)
        val=[r for b in ('original','handwritten') for r in rng.sample([x for x in val if x['block']==b],4)]
        a.epochs=1; a.skip_baseline=True; a.batch_size=min(a.batch_size,2); a.grad_accum=1
    out=a.out_dir or ROOT/('indic_chat_trial' if a.smoke else 'indic_chat_v1')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}. Choose a new --out-dir.')
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'run_config.json',{**vars(a),'data_dir':str(a.data_dir),'out_dir':str(out),'src_lang':SRC_LANG,'tgt_lang':TGT_LANG,'max_source':MAX_SOURCE,'max_target':MAX_TARGET,'train_rows':len(train),'validation_rows':len(val),'test_rows':len(test)})
    write_csv(out/'train_manifest.csv',train);write_csv(out/'validation_manifest.csv',val)

    import numpy as np
    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoModelForSeq2SeqLM,DataCollatorForSeq2Seq,
        Seq2SeqTrainingArguments,Seq2SeqTrainer,EarlyStoppingCallback,TrainerCallback,set_seed)
    from peft import LoraConfig, TaskType, get_peft_model, PeftModel
    set_seed(a.seed)
    cuda=torch.cuda.is_available()
    if not cuda:
        raise RuntimeError('CUDA unavailable. Use the existing GPU-enabled laptop venv, not Raspberry Pi.')
    bf16=cuda and torch.cuda.is_bf16_supported()
    dtype=torch.bfloat16 if bf16 else torch.float32
    device='cuda' if cuda else 'cpu'
    print('Device:',torch.cuda.get_device_name(0) if cuda else device,'| dtype:',dtype)
    if cuda: print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory/2**30:.2f} GiB')
    tok=load_tokenizer(a.base_model)
    # Source and target lengths checked before training, never silently truncated.
    lang=tok.get_lang_id(TGT_LANG)
    if lang==tok.unk_token_id: raise ValueError('Invalid target language tag')
    base=AutoModelForSeq2SeqLM.from_pretrained(a.base_model,dtype=dtype)
    if max(tok.get_vocab().values())>=base.get_input_embeddings().num_embeddings:
        raise ValueError('Tokenizer ID exceeds model embedding table')
    base.generation_config.forced_bos_token_id=lang
    base.generation_config.max_new_tokens=None
    base.generation_config.max_length=MAX_TARGET+1
    base.generation_config.num_beams=a.beams
    base.generation_config.do_sample=False
    base.generation_config.use_cache=True
    base.to(device)

    class Pairs(Dataset):
        def __init__(self,rows):
            self.src=tok([r['source'].strip() for r in rows],truncation=False)
            self.tgt=tok(text_target=[r['target'].strip() for r in rows],truncation=False)['input_ids']
            if any(x[0]!=tok.get_lang_id(SRC_LANG) or x[-1]!=tok.eos_token_id for x in self.src['input_ids']):
                raise ValueError('Unexpected source token framing')
            if any(x[0]!=tok.get_lang_id(TGT_LANG) or x[-1]!=tok.eos_token_id for x in self.tgt):
                raise ValueError('Unexpected target token framing')
            max_s=max(map(len,self.src['input_ids'])); max_t=max(map(len,self.tgt))
            print(f'Tokenized {len(rows)} rows | max source {max_s}, max target {max_t}')
            if max_s>MAX_SOURCE or max_t>MAX_TARGET:
                raise ValueError('Sequence too long. Review dataset or change shared length limits.')
        def __len__(self): return len(self.tgt)
        def __getitem__(self,i):
            return {'input_ids':self.src['input_ids'][i],'attention_mask':self.src['attention_mask'][i],'labels':self.tgt[i]}
    train_ds,val_ds=Pairs(train),Pairs(val)
    # No synthetic spelling substitutions: these can change English code-switch words or Punjabi meaning.
    if not a.skip_baseline:
        print('Pretrained baseline on VALIDATION only (same inference dtype and decoding)')
        preds=translate(base,tok,[r['source'] for r in val],a.batch_size,a.beams)
        report(val,preds,out,'zero_shot_validation',True)
    modules=['q_proj','k_proj','v_proj','out_proj','fc1','fc2']
    model=get_peft_model(base,LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM,r=a.rank,lora_alpha=2*a.rank,
          lora_dropout=a.dropout,target_modules=modules,bias='none'))
    model.config.use_cache=False
    model.print_trainable_parameters()
    n=sum(p.numel() for p in model.parameters() if p.requires_grad); total=sum(p.numel() for p in model.parameters())
    write_json(out/'parameter_counts.json',{'trainable':n,'total':total,'percent_trainable':100*n/total})
    # Explicit labels only: M2M100 shifts labels internally. No label smoothing, so Trainer retains labels.
    collator=DataCollatorForSeq2Seq(tok,model=None,label_pad_token_id=-100,pad_to_multiple_of=8 if cuda else None)
    def compute_metrics(ep):
        ids=ep.predictions[0] if isinstance(ep.predictions,tuple) else ep.predictions
        ids=np.where(ids<0,tok.pad_token_id,ids)
        preds=tok.batch_decode(ids,skip_special_tokens=True)
        if len(preds)!=len(val): raise RuntimeError('Unexpected validation prediction count')
        overall=score(preds,[r['target'] for r in val]); blocks=grouped_scores(val,preds)
        return {**{k:v for k,v in overall.items() if k!='sentences'},
                'chrf_original':blocks['original']['chrf'],'chrf_handwritten':blocks['handwritten']['chrf'],
                'chrf_macro':(blocks['original']['chrf']+blocks['handwritten']['chrf'])/2}
    class Guard(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            for k in ('loss','eval_loss','grad_norm'):
                if k in (logs or {}) and not math.isfinite(float(logs[k])):
                    raise FloatingPointError(f'Nonfinite {k}: {logs[k]}')
    args=Seq2SeqTrainingArguments(output_dir=str(out/'checkpoints'),
        per_device_train_batch_size=a.batch_size,per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,learning_rate=a.lr,optim='adamw_torch',
        weight_decay=.01,warmup_ratio=0. if a.smoke else .05,lr_scheduler_type='linear',num_train_epochs=a.epochs,
        eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,load_best_model_at_end=True,
        metric_for_best_model='chrf_macro',greater_is_better=True,predict_with_generate=True,
        generation_max_length=MAX_TARGET+1,generation_num_beams=a.beams,
        bf16=bf16,fp16=False,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        max_grad_norm=1.,label_smoothing_factor=0.,logging_steps=10,logging_first_step=True,
        logging_nan_inf_filter=False,seed=a.seed,data_seed=a.seed,dataloader_num_workers=0,
        dataloader_pin_memory=cuda,report_to='none',remove_unused_columns=False)
    trainer=Seq2SeqTrainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,
        processing_class=tok,data_collator=collator,compute_metrics=compute_metrics,
        callbacks=[Guard(),EarlyStoppingCallback(early_stopping_patience=a.patience)])
    trainer.train()
    best=trainer.state.best_model_checkpoint
    if not best: raise RuntimeError('No best checkpoint was saved')
    print('Best checkpoint:',best)
    adapter_dir=out/'best_adapter';trainer.model.save_pretrained(adapter_dir);tok.save_pretrained(adapter_dir)
    history=trainer.state.log_history
    write_json(out/'trainer_history.json',history)
    vals=[r for r in history if 'eval_loss' in r]; losses=defaultdict(list)
    for r in history:
        if 'loss' in r and 'epoch' in r: losses[math.ceil(r['epoch']-1e-8)].append(r['loss'])
    epoch_rows=[{'epoch':r['epoch'],'train_loss_logged_mean':sum(losses[round(r['epoch'])])/len(losses[round(r['epoch'])]) if losses[round(r['epoch'])] else None,
                 **{k:v for k,v in r.items() if k.startswith('eval_')}} for r in vals]
    write_csv(out/'epoch_metrics.csv',epoch_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name,keys in [('loss',['train_loss_logged_mean','eval_loss']),('chrf',['eval_chrf_original','eval_chrf_handwritten','eval_chrf_macro']),('bleu',['eval_bleu']),('exact',['eval_exact_percent'])]:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for k in keys: ax.plot([r['epoch'] for r in epoch_rows],[r[k] for r in epoch_rows],marker='o',label=k)
        ax.set_xlabel('Epoch');ax.set_title(name);ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/f'{name}_graph.png',dpi=150);plt.close(fig)
    # Evaluate adapter, then reload base in FP32 on CPU and merge, and compare outputs.
    adapter_preds=translate(trainer.model,tok,[r['source'] for r in val],a.batch_size,a.beams)
    report(val,adapter_preds,out,'adapter_validation',True)
    del trainer,model,base
    import gc
    gc.collect()
    if cuda: torch.cuda.empty_cache()
    fresh=AutoModelForSeq2SeqLM.from_pretrained(a.base_model,dtype=torch.float32)
    merged=PeftModel.from_pretrained(fresh,adapter_dir).merge_and_unload(safe_merge=True)
    merged.config.use_cache=True
    merged.generation_config.forced_bos_token_id=lang
    merged.generation_config.max_new_tokens=None
    merged.generation_config.max_length=MAX_TARGET+1
    merged.generation_config.num_beams=a.beams
    merged.generation_config.do_sample=False
    merged.generation_config.use_cache=True
    model_dir=out/'best_model'; merged.save_pretrained(model_dir,safe_serialization=True);tok.save_pretrained(model_dir)
    merged.to(device=device,dtype=dtype)
    merged_preds=translate(merged,tok,[r['source'] for r in val],a.batch_size,a.beams)
    merged_metrics=report(val,merged_preds,out,'validation',True)
    same=sum(x==y for x,y in zip(adapter_preds,merged_preds))
    write_json(out/'merge_check.json',{'exact_prediction_matches':same,'total':len(val),'note':'FP32 merge evaluated with same inference dtype as adapter; rounding may change outputs.'})
    print(f'Merge check: {same}/{len(val)} exact prediction matches.')
    print('Saved merged model:',model_dir)
    if not a.skip_baseline:
        baseline_metrics=json.loads((out/'zero_shot_validation_metrics.json').read_text(encoding='utf-8'))
        def macro(m): return (m['original']['chrf']+m['handwritten']['chrf'])/2
        comparison={'pretrained':baseline_metrics,'fine_tuned_merged':merged_metrics,
                    'pretrained_macro_chrf':macro(baseline_metrics),'merged_macro_chrf':macro(merged_metrics)}
        write_json(out/'model_comparison.json',comparison)
        print(f"Macro chrF: {comparison['pretrained_macro_chrf']:.2f} -> {comparison['merged_macro_chrf']:.2f}")
        print('Provisional preference by macro chrF:', 'fine-tuned' if macro(merged_metrics)>macro(baseline_metrics) else 'pretrained')
    print('Locked test not translated. Keep it untouched until final model selection.')

if __name__=='__main__': main()
