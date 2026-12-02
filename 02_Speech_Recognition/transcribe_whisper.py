"""Transcribe a short audio file with the saved Whisper model, optionally using CNN."""
import argparse
from whisper_data import make_runner,load_wave,normalize
from evaluate_whisper import load_asr,transcribe

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio')
    p.add_argument('--model',default=r'C:\whisper_test\whisper_refined_small\best_model')
    p.add_argument('--cnn-model',default=None,help='Optional path to CNN ONNX; omit for raw audio')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.threads<1: p.error('threads must be positive')
    import torch
    torch.set_num_threads(a.threads)
    runner=make_runner(a.cnn_model,a.threads)
    processor,model,device=load_asr(a.model,a.device)
    wave=load_wave(dict(audio=a.audio,condition='denoised' if runner else 'clean'),runner)
    print('Transcription:',normalize(transcribe(wave,processor,model,device)))

if __name__=='__main__': main()
