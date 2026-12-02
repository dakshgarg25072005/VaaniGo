"""Train a V2 residual spectrogram CNN, evaluate, and export FP32/INT8 ONNX.

Keep pi_infer.py next to this file. Dataset CSVs contain noisy/clean audio pairs.
Default paths match the original Windows project; all paths can be overridden.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from pi_infer import (SAMPLE_RATE, N_FFT, HOP_LENGTH, WIN_LENGTH, FREQ_BINS,
                      EPS, MARGIN_FRAMES, read_audio, frontend, denoise,
                      make_onnx_runner, scores)

DURATION = 4
NUM_SAMPLES = SAMPLE_RATE * DURATION
N_FRAMES = 1 + NUM_SAMPLES // HOP_LENGTH
BASE_CHANNELS = (16, 32, 64, 64, 32, 16)


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-csv', type=Path, default=Path(r'C:\Dataset\ns_train.csv'))
    p.add_argument('--test-csv', type=Path, default=Path(r'C:\Dataset\ns_test.csv'))
    p.add_argument('--data-root', type=Path, default=Path(r'C:\Dataset'))
    p.add_argument('--out-dir', type=Path, default=Path(r'C:\whisper_test\cnn_combined'))
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--val-frac', type=float, default=0.10)
    p.add_argument('--width', type=float, default=1.0, help='0.5 = about one quarter of convolution MACs')
    p.add_argument('--workers', type=int, default=0, help='0 is safest on Windows')
    p.add_argument('--cache-mb', type=int, default=512, help='RAM cache; disabled when workers > 0')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--calib-samples', type=int, default=100)
    p.add_argument('--calib-method', choices=['minmax', 'percentile', 'entropy'], default='minmax')
    p.add_argument('--onnx-eval-clips', type=int, default=30, help='Validation clips for export checks')
    p.add_argument('--chunk-frames', type=int, default=128, help='0 = whole spectrogram in one call')
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--dry-run', action='store_true', help='Check CSVs, paths, split, model size; no training')
    p.add_argument('--skip-export', action='store_true')
    p.add_argument('--skip-int8', action='store_true')
    p.add_argument('--overwrite', action='store_true', help='Permit replacing existing output files')
    a = p.parse_args()
    if not (0 < a.val_frac < 1 and 0 < a.width <= 2 and a.lr > 0):
        p.error('Require 0 < val-frac < 1, 0 < width <= 2 and positive learning rate')
    if min(a.epochs, a.batch_size, a.patience, a.calib_samples, a.onnx_eval_clips, a.cpu_threads) < 1:
        p.error('Epochs, batch size, patience, calibration/evaluation counts and threads must be positive')
    if min(a.workers, a.cache_mb, a.chunk_frames) < 0:
        p.error('Workers, cache and chunk frames must be nonnegative')
    return a


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def read_pairs(csv_path, root):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    def column(choices):
        for c in choices:
            if c in df.columns:
                return c
        raise ValueError(f'{csv_path}: expected one of {choices}, got {list(df.columns)}')
    noisy = column(['noisy_audio', 'noisy_path', 'noisy_file', 'noisy'])
    clean = column(['clean_audio', 'clean_path', 'clean_file', 'clean', 'audio'])
    df = df[[noisy, clean]].rename(columns={noisy: 'noisy_audio', clean: 'clean_audio'})
    if df.isna().any().any():
        raise ValueError(f'{csv_path}: missing audio paths; fix these rows before training')
    def canonical(value):
        p = Path(str(value).strip()).expanduser()
        if not p.is_absolute():
            p = root / p
        return os.path.normcase(str(p.resolve()))
    for c in df.columns:
        df[c] = df[c].map(canonical)
    df = df.drop_duplicates().reset_index(drop=True)
    missing = sorted({p for c in df.columns for p in df[c].unique() if not Path(p).is_file()})
    if missing:
        raise FileNotFoundError(f'{csv_path}: {len(missing)} missing files, examples: {missing[:5]}')
    if df.empty:
        raise ValueError(f'{csv_path} is empty')
    if (df.noisy_audio == df.clean_audio).any():
        print(f'WARNING: {csv_path} contains identical noisy/clean paths.')
    if df.groupby('noisy_audio').clean_audio.nunique().max() > 1:
        raise ValueError(f'{csv_path}: a noisy file has multiple different clean targets')
    return df


def load_splits(a):
    train = read_pairs(a.train_csv, a.data_root)
    test = read_pairs(a.test_csv, a.data_root)
    overlap = set(train.clean_audio) & set(test.clean_audio)
    noisy_overlap = set(train.noisy_audio) & set(test.noisy_audio)
    if overlap or noisy_overlap:
        raise ValueError(f'Train/test leakage: {len(overlap)} shared clean paths, '
                         f'{len(noisy_overlap)} shared noisy paths; examples: {sorted(overlap | noisy_overlap)[:3]}')
    ids = sorted(train.clean_audio.unique())
    if len(ids) < 2:
        raise ValueError('Need at least two distinct training clean recordings for validation split')
    random.Random(a.seed).shuffle(ids)
    n_val = min(len(ids)-1, max(1, round(len(ids) * a.val_frac)))
    mask = train.clean_audio.isin(ids[:n_val])
    fit, val = train[~mask].reset_index(drop=True), train[mask].reset_index(drop=True)
    for name, frame in [('Train', fit), ('Validation', val), ('Test', test)]:
        print(f'{name}: {len(frame)} pairs, {frame.clean_audio.nunique()} unique clean recordings')
    print('Path-level leakage checks passed. This is recording-level, not speaker-level splitting.')
    return fit, val, test


class AudioCache:
    def __init__(self, mb):
        self.limit = mb * 1024 * 1024
        self.bytes = 0
        self.items = OrderedDict()

    def load(self, path):
        if path in self.items:
            self.items.move_to_end(path)
            return self.items[path]
        audio = read_audio(path)
        if self.limit and audio.nbytes <= self.limit:
            while self.bytes + audio.nbytes > self.limit:
                _, old = self.items.popitem(last=False)
                self.bytes -= old.nbytes
            self.items[path] = audio
            self.bytes += audio.nbytes
        return audio


class NoiseDataset(Dataset):
    def __init__(self, df, training, cache):
        self.pairs = list(zip(df.noisy_audio, df.clean_audio))
        self.training = training
        self.cache = cache

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        noisy, clean = (self.cache.load(p) for p in self.pairs[i])
        n = min(len(noisy), len(clean))
        if n < NUM_SAMPLES:
            noisy = np.pad(noisy[:n], (0, NUM_SAMPLES-n))
            clean = np.pad(clean[:n], (0, NUM_SAMPLES-n))
        else:
            start = random.randint(0, n-NUM_SAMPLES) if self.training else (n-NUM_SAMPLES)//2
            noisy, clean = noisy[start:start+NUM_SAMPLES], clean[start:start+NUM_SAMPLES]
        return torch.from_numpy(noisy.copy()), torch.from_numpy(clean.copy())


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(WIN_LENGTH, periodic=True))

    def logmag(self, wav):
        spec = torch.stft(wav.float(), N_FFT, HOP_LENGTH, WIN_LENGTH,
                          self.window, center=True, pad_mode='constant',
                          normalized=False, return_complex=True)
        return torch.log1p(spec.abs()).unsqueeze(1)

    def forward(self, noisy, clean):
        noisy, clean = self.logmag(noisy), self.logmag(clean)
        scale = noisy.amax(dim=(2, 3), keepdim=True).clamp_min(EPS)
        return noisy / scale, clean / scale


class ResidualDenoisingCNN(nn.Module):
    def __init__(self, width=1.0):
        super().__init__()
        ch = [1] + [max(4, round(c * width)) for c in BASE_CHANNELS] + [1]
        layers = []
        for i in range(6):
            layers += [nn.Conv2d(ch[i], ch[i+1], 3, padding=1),
                       nn.BatchNorm2d(ch[i+1]), nn.ReLU()]
        layers.append(nn.Conv2d(ch[-2], 1, 3, padding=1))
        # Preserve the original full-width checkpoint keys (cnn.*).
        self.cnn = nn.Sequential(*layers)

    def forward(self, noisy):
        predicted_noise = self.cnn(noisy)
        return noisy - predicted_noise, predicted_noise


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(df, training, cache, a, device):
    return DataLoader(NoiseDataset(df, training, cache), batch_size=a.batch_size,
                      shuffle=training, num_workers=a.workers, pin_memory=device.type == 'cuda',
                      persistent_workers=a.workers > 0 and training,
                      worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(a.seed + (0 if training else 1)))


def validate_frontend(fe, device):
    """Numerical check of training vs Pi preprocessing on identical audio."""
    audio = np.random.default_rng(123).normal(0, 0.15, NUM_SAMPLES).astype(np.float32)
    expected, _, _ = frontend(audio)
    with torch.no_grad():
        wav = torch.from_numpy(audio[None]).to(device)
        observed, _ = fe(wav, wav)
    error = float(np.max(np.abs(expected - observed[0, 0].cpu().numpy())))
    print(f'Training/Pi frontend max absolute difference: {error:.2e}')
    if error > 1e-4:
        raise RuntimeError('Frontend parity check failed')


@torch.no_grad()
def eval_loss(model, loader, fe, device, amp):
    model.eval()
    totals = np.zeros(3, dtype=np.float64)
    count = 0
    for noisy_w, clean_w in loader:
        noisy, clean = fe(noisy_w.to(device, non_blocking=True), clean_w.to(device, non_blocking=True))
        with torch.autocast(device_type=device.type, enabled=amp):
            enhanced, _ = model(noisy)
        enhanced = enhanced.float()
        b = len(noisy)
        totals += b * np.array([F.mse_loss(enhanced, clean).item(),
                                F.mse_loss(enhanced.clamp(0, 1), clean).item(),
                                F.mse_loss(noisy, clean).item()])
        count += b
    values = totals / count
    if not np.isfinite(values).all():
        raise RuntimeError('Non-finite validation/test loss')
    return dict(raw_mse=float(values[0]), deployed_mse=float(values[1]), noisy_mse=float(values[2]))


def train(model, train_loader, val_loader, fe, device, amp, a, out):
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=2)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best, bad, history = float('inf'), 0, []
    path = out / 'spectrogram_cnn_v2.pth'
    for epoch in range(1, a.epochs+1):
        model.train()
        total, count, t0 = 0.0, 0, time.perf_counter()
        for step, (noisy_w, clean_w) in enumerate(train_loader, 1):
            with torch.no_grad():
                noisy, clean = fe(noisy_w.to(device, non_blocking=True), clean_w.to(device, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                enhanced, _ = model(noisy)
            # Original noise-target MSE is algebraically the same as this MSE.
            loss = F.mse_loss(enhanced.float(), clean)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss; check data or disable AMP')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            b = len(noisy)
            total += loss.item()*b
            count += b
            if step % 50 == 0:
                print(f'  Epoch {epoch}/{a.epochs} | step {step}/{len(train_loader)} | loss {loss.item():.6f}', flush=True)
        val = eval_loss(model, val_loader, fe, device, amp)
        # Select by actual deployed (clipped) MSE; log raw validation MSE separately.
        score = val['deployed_mse']
        sched.step(score)
        saved = score < best - 1e-7
        if saved:
            best, bad = score, 0
            torch.save(model.state_dict(), path)
        else:
            bad += 1
        history.append(dict(epoch=epoch, train_loss=total/count, val_raw_loss=val['raw_mse'],
                            val_deployed_loss=score, val_noisy_loss=val['noisy_mse'],
                            lr=opt.param_groups[0]['lr'], seconds=time.perf_counter()-t0, best=saved))
        pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
        print(f'Epoch {epoch:2d} | train {total/count:.6f} | val raw {val["raw_mse"]:.6f} | '
              f'val deployed {score:.6f} | LR {opt.param_groups[0]["lr"]:.2e} | '
              f'{history[-1]["seconds"]:.1f}s' + (' | BEST SAVED' if saved else ''), flush=True)
        if bad >= a.patience:
            print(f'Early stopping after {bad} epochs without improvement')
            break
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h = pd.DataFrame(history)
    plt.figure(figsize=(9, 5))
    for column, label in [('train_loss','Train raw MSE'), ('val_raw_loss','Validation raw MSE'),
                          ('val_deployed_loss','Validation deployed MSE')]:
        plt.plot(h.epoch, h[column], marker='o', label=label)
    plt.xlabel('Epoch'); plt.ylabel('Normalized log-spectrogram MSE'); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out / 'loss_graph.png', dpi=180); plt.close()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return path


def torch_runner(model, device):
    model.eval()
    @torch.inference_mode()
    def run(x):
        enhanced, _ = model(torch.from_numpy(x).to(device))
        return enhanced.float().cpu().numpy()
    return run


def finite_or_none(v):
    return float(v) if np.isfinite(v) else None


def full_test(df, runner, cache, a, out):
    rows = []
    for i, r in enumerate(df.itertuples(index=False), 1):
        noisy, clean = cache.load(r.noisy_audio), cache.load(r.clean_audio)
        enhanced, network = denoise(noisy, runner, a.chunk_frames)
        m = re.search(r'(?<!\d)(\d+)\s*dB(?![A-Za-z])', Path(r.noisy_audio).name, re.I)
        clean_name = Path(r.clean_audio).name.lower()
        source = 'own' if 'own_' in clean_name else ('common_voice' if 'common_voice' in r.clean_audio.lower() else 'unknown')
        rows.append(dict(noisy_audio=r.noisy_audio, clean_audio=r.clean_audio,
                         source=source, noise_level_db=int(m.group(1)) if m else None,
                         duration_sec=len(noisy)/SAMPLE_RATE, length_difference_samples=len(noisy)-len(clean),
                         network_sec=network, **scores(clean, noisy, enhanced)))
        if i % 50 == 0 or i == len(df):
            print(f'Full-length test: {i}/{len(df)}', flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / 'test_clip_metrics.csv', index=False)
    metric_cols = [c for c in results if c.startswith(('snr_', 'si_sdr_'))]
    summary = {c: finite_or_none(results[c].mean()) for c in metric_cols}
    summary['num_clips'] = len(results)
    summary['valid_si_sdr_gain_clips'] = int(results.si_sdr_gain_db.count())
    summary['valid_snr_gain_clips'] = int(results.snr_gain_db.count())
    summary['length_mismatch_clips'] = int((results.length_difference_samples != 0).sum())
    for group in ['noise_level_db', 'source']:
        table = results.groupby(group, dropna=False).agg(
            clips=('snr_gain_db','size'), snr_gain_db=('snr_gain_db','mean'),
            si_sdr_gain_db=('si_sdr_gain_db','mean'))
        table.to_csv(out / f'test_by_{group}.csv')
        print(f'\nBy {group}:\n{table.round(3).to_string()}')
    print('\nFull-length test metrics:', json.dumps(summary, indent=2))
    return summary


class Deploy(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, x):
        return (x - self.net(x)).clamp(0, 1)


def fuse_for_deploy(model):
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    m = copy.deepcopy(model).cpu().eval()
    layers = list(m.cnn.children())
    fused, i = [], 0
    while i < len(layers):
        if (isinstance(layers[i], nn.Conv2d) and i+1 < len(layers)
                and isinstance(layers[i+1], nn.BatchNorm2d)):
            fused.append(fuse_conv_bn_eval(layers[i], layers[i+1])); i += 2
        else:
            fused.append(layers[i]); i += 1
    return Deploy(nn.Sequential(*fused)).eval()


def export_fp32(model, path):
    import onnx
    deploy = fuse_for_deploy(model)
    x = torch.rand(1, 1, FREQ_BINS, 64)
    original = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        error = (deploy(x) - original(x)[0].clamp(0, 1)).abs().max().item()
    print(f'BatchNorm folding error: {error:.2e}')
    if error > 1e-4:
        raise RuntimeError('BatchNorm folding parity failed')
    kwargs = dict(input_names=['spectrogram'], output_names=['enhanced'],
                  dynamic_axes={'spectrogram': {0:'batch', 3:'time'}, 'enhanced': {0:'batch', 3:'time'}},
                  opset_version=17, do_constant_folding=True)
    try:
        torch.onnx.export(deploy, x, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(deploy, x, str(path), **kwargs)
    onnx.checker.check_model(str(path))
    return error


def quantize_int8(fp32, int8, calibration, method):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                          QuantFormat, QuantType, quantize_static)
    class Reader(CalibrationDataReader):
        def __init__(self, arrays):
            self.arrays = arrays
            self.rewind()
        def rewind(self):
            self.it = iter(self.arrays)
        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {'spectrogram': x}
    quantize_static(str(fp32), str(int8), Reader(calibration), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    calibrate_method={'minmax':CalibrationMethod.MinMax, 'percentile':CalibrationMethod.Percentile,
                                      'entropy':CalibrationMethod.Entropy}[method])
    import onnx
    onnx.checker.check_model(str(int8))


def selected_indices(n, max_n, seed):
    return np.random.default_rng(seed).choice(n, min(n, max_n), replace=False)


def export_models(model, device, fit, val, cache, a, out):
    deploy_dir = out / 'pi_deploy'
    deploy_dir.mkdir(exist_ok=True)
    fp32, int8 = deploy_dir / 'cnn_fp32.onnx', deploy_dir / 'cnn_int8.onnx'
    # On explicit overwrite, do not accidentally retain an obsolete INT8 model/config.
    for p in (fp32, int8, deploy_dir/'deploy_config.json', deploy_dir/'onnx_validation_metrics.csv'):
        if p.exists():
            p.unlink()
    folding_error = export_fp32(model, fp32)
    run32 = make_onnx_runner(fp32, a.cpu_threads)
    original = torch_runner(model, device)
    ds_val = NoiseDataset(val, False, cache)
    indices = selected_indices(len(ds_val), a.onnx_eval_clips, a.seed+1)
    rows = []
    spec_error, wave_error = 0.0, 0.0
    # Check model parity on real held-out input at several variable lengths.
    for i in indices[:5]:
        noisy_w, _ = ds_val[int(i)]
        audio = noisy_w.numpy()
        norm, _, _ = frontend(audio)
        for frames in (37, 128):
            x = np.ascontiguousarray(norm[None, None, :, :frames])
            spec_error = max(spec_error, float(np.max(np.abs(np.clip(original(x),0,1)-run32(x)))))
        y_t, _ = denoise(audio, original, a.chunk_frames)
        y_o, _ = denoise(audio, run32, a.chunk_frames)
        wave_error = max(wave_error, float(np.max(np.abs(y_t-y_o))))
    print(f'FP32 ONNX parity: spectrogram {spec_error:.2e}, waveform {wave_error:.2e}')
    if spec_error > 1e-3 or wave_error > 1e-3:
        raise RuntimeError('FP32 export parity failed; do not deploy this model')
    run8, int8_error = None, None
    if not a.skip_int8:
        try:
            ds_fit = NoiseDataset(fit, False, cache)
            calib = []
            for i in selected_indices(len(ds_fit), a.calib_samples, a.seed):
                x, _, _ = frontend(ds_fit[int(i)][0].numpy())
                calib.append(np.ascontiguousarray(x[None, None]))
            quantize_int8(fp32, int8, calib, a.calib_method)
            run8 = make_onnx_runner(int8, a.cpu_threads)
        except Exception as e:
            int8_error = str(e)
            print(f'WARNING: INT8 export unavailable: {e}. FP32 remains usable.')
            if int8.exists():
                int8.unlink()
    # Same validation crops and same inference frontend for both ONNX models.
    # Warm up each runner before measuring. Do not tune on the held-out test set.
    warmup = ds_val[int(indices[0])][0].numpy()
    denoise(warmup, run32, a.chunk_frames)
    if run8 is not None:
        try:
            denoise(warmup, run8, a.chunk_frames)
        except Exception as e:
            int8_error = str(e); run8 = None
            print(f'WARNING: INT8 inference failed: {e}')
    for i in indices:
        noisy, clean = (x.numpy() for x in ds_val[int(i)])
        row = {'validation_index': int(i)}
        for name, runner in [('fp32', run32), ('int8', run8)]:
            if runner is None:
                continue
            try:
                t0 = time.perf_counter()
                enhanced, network = denoise(noisy, runner, a.chunk_frames)
                row.update({f'{name}_network_sec':network, f'{name}_total_sec':time.perf_counter()-t0,
                            **{f'{name}_{k}':v for k,v in scores(clean,noisy,enhanced).items()}})
            except Exception as e:
                if name == 'fp32':
                    raise
                int8_error = str(e); run8 = None
                print(f'WARNING: INT8 validation failed: {e}')
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(deploy_dir/'onnx_validation_metrics.csv', index=False)
    g32 = finite_or_none(table.fp32_si_sdr_gain_db.mean())
    g8, drop = None, None
    if run8 is not None:
        paired = table[['fp32_si_sdr_gain_db','int8_si_sdr_gain_db']].dropna()
        if not paired.empty:
            g8 = float(paired.int8_si_sdr_gain_db.mean())
            drop = float((paired.fp32_si_sdr_gain_db-paired.int8_si_sdr_gain_db).mean())
    # Undefined/missing SI-SDR must never count as a successful quality gate.
    passed = bool(run8 is not None and drop is not None and drop <= 0.3
                  and table.int8_si_sdr_gain_db.notna().equals(table.fp32_si_sdr_gain_db.notna()))
    cfg = dict(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH,
               freq_bins=FREQ_BINS, preprocessing='logmag_noisy_max_v1', margin_frames=MARGIN_FRAMES,
               output_clip=[0,1], input_name='spectrogram', output_name='enhanced', width=a.width,
               recommended_model='cnn_int8.onnx' if passed else 'cnn_fp32.onnx',
               int8_quality_gate_passed=passed, int8_error=int8_error, calibration_method=a.calib_method,
               validation_clips=len(table), fp32_si_sdr_gain_db=g32, int8_si_sdr_gain_db=g8,
               int8_si_sdr_drop_db=drop, fp32_spectrogram_parity_max=spec_error,
               fp32_waveform_parity_max=wave_error, bn_fold_max_error=folding_error,
               pc_fp32_total_ms=1000*float(table.fp32_total_sec.median()),
               pc_int8_total_ms=1000*float(table.int8_total_sec.median()) if run8 is not None else None,
               fp32_size_bytes=fp32.stat().st_size, int8_size_bytes=int8.stat().st_size if int8.exists() else None)
    write_json(deploy_dir/'deploy_config.json', cfg)
    print('\nDeployment report (PC, not Raspberry Pi):\n'+json.dumps(cfg, indent=2))
    if not passed and run8 is not None:
        print('INT8 did not pass quality gate. Use FP32 or recalibrate using validation results.')
    print('Copy pi_infer.py, deploy_config.json and the ONNX model(s) to the Pi.')


def main():
    a = get_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(a.cpu_threads)
    fit, val, test = load_splits(a)
    model = ResidualDenoisingCNN(a.width)
    params = sum(p.numel() for p in model.parameters())
    macs = sum(m.in_channels*m.out_channels*9 for m in model.modules() if isinstance(m,nn.Conv2d))
    print(f'Model width={a.width:g} | {params:,} parameters | {macs*FREQ_BINS*N_FRAMES/1e9:.3f} GMACs per 4s crop')
    if a.dry_run:
        print('Dry run complete. No training or output files created. Audio existence checked; decoding occurs during training.')
        return
    out = a.out_dir
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        raise FileExistsError(f'{out} is nonempty; choose a new --out-dir or explicitly use --overwrite')
    out.mkdir(parents=True, exist_ok=True)
    if a.overwrite:
        for p in [out/'export_failure.json', out/'spectrogram_cnn_v2.pth',
                  out/'pi_deploy'/'deploy_config.json', out/'pi_deploy'/'cnn_fp32.onnx',
                  out/'pi_deploy'/'cnn_int8.onnx', out/'pi_deploy'/'onnx_validation_metrics.csv']:
            if p.is_file():
                p.unlink()
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available in this PyTorch installation')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device)
    amp = device.type == 'cuda' and not a.no_amp
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cudnn.benchmark = True
    print(f'Device: {device} | AMP: {amp}')
    if a.workers and a.cache_mb:
        print('RAM cache disabled with multiple workers to prevent duplicated cache memory.')
    cache = AudioCache(0 if a.workers else a.cache_mb)
    model = model.to(device)
    fe = Frontend().to(device)
    validate_frontend(fe, device)
    write_json(out/'training_config.json', {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    for name, frame in [('train',fit),('validation',val),('test',test)]:
        frame.to_csv(out/f'{name}_split.csv', index=False)
    train_loader = make_loader(fit, True, cache, a, device)
    val_loader = make_loader(val, False, cache, a, device)
    train(model, train_loader, val_loader, fe, device, amp, a, out)
    del train_loader, val_loader
    # Export choices use validation only, before final held-out test results.
    if not a.skip_export:
        try:
            export_models(model, device, fit, val, cache, a, out)
        except Exception as e:
            print(f'WARNING: ONNX export/check failed: {e}. PyTorch checkpoint is saved; do not use unverified ONNX files.')
            write_json(out/'export_failure.json', {'error': str(e)})
    test_loader = make_loader(test, False, cache, a, device)
    loss = eval_loss(model, test_loader, fe, device, amp)
    del test_loader
    metrics = full_test(test, torch_runner(model, device), cache, a, out)
    metrics['center_crop_mse'] = loss
    write_json(out/'test_metrics.json', metrics)
    print(f'Finished. Results: {out.resolve()}')


if __name__ == '__main__':
    main()
