"""Raspberry Pi/PC ONNX inference for the combined CNN. No PyTorch needed.

The NumPy STFT matches train_cnn_combined.py: centered constant padding,
periodic Hann, unnormalized FFT and log1p magnitude / noisy logmag max.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 128
WIN_LENGTH = 512
FREQ_BINS = N_FFT // 2 + 1
EPS = 1e-6
# Seven 3x3 convolutions with stride 1: receptive-field radius = 7 frames.
MARGIN_FRAMES = 7
WINDOW = np.hanning(WIN_LENGTH + 1)[:-1].astype(np.float32)


def read_audio(path):
    """Read mono float32 audio, resampled to 16 kHz if needed."""
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        divisor = math.gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, sr // divisor)
    audio = np.asarray(audio, dtype=np.float32)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    return audio


def stft(audio):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected nonempty, finite mono waveform")
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
    return np.fft.rfft(frames * WINDOW, axis=-1).T.astype(np.complex64)


def istft(spec, length):
    frames = np.fft.irfft(spec.T, n=N_FFT, axis=-1).astype(np.float32)
    size = N_FFT + HOP_LENGTH * (len(frames) - 1)
    output = np.zeros(size, dtype=np.float32)
    weight = np.zeros(size, dtype=np.float32)
    window_sq = WINDOW ** 2
    for i, frame in enumerate(frames):
        start = i * HOP_LENGTH
        output[start:start + N_FFT] += frame * WINDOW
        weight[start:start + N_FFT] += window_sq
    np.divide(output, weight, out=output, where=weight > 1e-10)
    result = output[N_FFT // 2:N_FFT // 2 + length]
    if len(result) < length:
        result = np.pad(result, (0, length - len(result)))
    return result.astype(np.float32, copy=False)


def frontend(audio):
    spec = stft(audio)
    logmag = np.log1p(np.abs(spec)).astype(np.float32)
    scale = max(float(logmag.max()), EPS)
    return (logmag / scale).astype(np.float32), spec, scale


def infer_chunks(normalized, runner, chunk_frames=128, margin=MARGIN_FRAMES):
    """Use context on both sides; retain only the central output frames.

    A single global normalization is used, never a separate scale per tile.
    chunk_frames=0 runs the entire spectrogram in one call.
    """
    if chunk_frames < 0 or margin < MARGIN_FRAMES:
        raise ValueError("Invalid chunk size or insufficient CNN context")
    normalized = np.asarray(normalized, dtype=np.float32)
    if normalized.ndim != 2 or normalized.shape[0] != FREQ_BINS:
        raise ValueError("Expected a [257, time] spectrogram")
    frames = normalized.shape[1]
    step = chunk_frames or frames
    output = np.empty_like(normalized)
    for start in range(0, frames, step):
        end = min(start + step, frames)
        left, right = max(0, start - margin), min(frames, end + margin)
        x = np.ascontiguousarray(normalized[None, None, :, left:right])
        y = np.asarray(runner(x), dtype=np.float32)
        if y.shape != x.shape or not np.isfinite(y).all():
            raise RuntimeError(f"Invalid CNN output: {y.shape}; expected {x.shape}")
        output[:, start:end] = y[0, 0, :, start-left:end-left]
    return output


def denoise(audio, runner, chunk_frames=128, margin=MARGIN_FRAMES):
    """Returns enhanced waveform and measured network-only wall time."""
    norm, spec, scale = frontend(audio)
    t0 = time.perf_counter()
    enhanced = infer_chunks(norm, runner, chunk_frames, margin)
    network_seconds = time.perf_counter() - t0
    # Same [0,1] constraint as the original live pipeline.
    magnitude = np.expm1(np.clip(enhanced, 0, 1) * scale)
    phase = np.exp(1j * np.angle(spec))
    out = istft(magnitude * phase, len(audio))
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite reconstructed waveform")
    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out /= peak
    return out, network_seconds


def snr(ref, est):
    ref, est = np.asarray(ref, dtype=np.float64), np.asarray(est, dtype=np.float64)
    energy = float(ref @ ref)
    if energy < 1e-10:
        return np.nan
    error = ref-est
    return float(10*np.log10((energy+1e-10)/(float(error @ error)+1e-10)))


def si_sdr(ref, est):
    ref, est = np.asarray(ref, dtype=np.float64), np.asarray(est, dtype=np.float64)
    ref, est = ref-ref.mean(), est-est.mean()
    energy = float(ref @ ref)
    if energy < 1e-10 or float(est @ est) < 1e-10:
        return np.nan
    proj = (float(est @ ref)/energy)*ref
    error = est-proj
    return float(10*np.log10((float(proj @ proj)+1e-10)/(float(error @ error)+1e-10)))


def scores(clean, noisy, enhanced):
    n = min(len(clean), len(noisy), len(enhanced))
    clean, noisy, enhanced = clean[:n], noisy[:n], enhanced[:n]
    sb, sa = snr(clean, noisy), snr(clean, enhanced)
    db, da = si_sdr(clean, noisy), si_sdr(clean, enhanced)
    return dict(snr_before_db=sb, snr_after_db=sa, snr_gain_db=sa-sb,
                si_sdr_before_db=db, si_sdr_after_db=da, si_sdr_gain_db=da-db)



def make_onnx_runner(model_path, threads=4):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(model_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda x: session.run(None, {name: x})[0]


def check_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = dict(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
                    win_length=WIN_LENGTH, preprocessing="logmag_noisy_max_v1",
                    margin_frames=MARGIN_FRAMES, output_clip=[0, 1])
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Model config mismatch for {key}: {cfg.get(key)!r} != {value!r}")
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Noisy audio file")
    parser.add_argument("output", type=Path, help="Enhanced WAV output")
    parser.add_argument("--reference", type=Path, help="Optional time-aligned clean recording for SNR/SI-SDR")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to deploy_config.json next to model")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-frames", type=int, default=128, help="0 = entire clip at once")
    parser.add_argument("--runs", type=int, default=3, help="Timed runs after warm-up")
    args = parser.parse_args()
    if args.threads < 1 or args.runs < 1 or args.chunk_frames < 0:
        parser.error("threads/runs must be positive and chunk-frames nonnegative")
    cfg = check_config(args.config or args.model.parent / "deploy_config.json")
    if args.model.name == "cnn_int8.onnx" and not cfg.get("int8_quality_gate_passed"):
        print("WARNING: INT8 did not pass validation quality checks; FP32 is recommended.")
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a different output path to avoid overwriting the input")
    import soundfile as sf
    runner = make_onnx_runner(args.model, args.threads)
    audio = read_audio(args.input)
    denoise(audio, runner, args.chunk_frames)  # warm-up, not included in benchmark
    totals, networks = [], []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        enhanced, net = denoise(audio, runner, args.chunk_frames)
        totals.append(time.perf_counter() - t0)
        networks.append(net)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), enhanced, SAMPLE_RATE, subtype="PCM_16")
    duration = len(audio) / SAMPLE_RATE
    total, net = float(np.median(totals)), float(np.median(networks))
    print(f"Model: {args.model.name} | audio: {duration:.3f} s | threads: {args.threads}")
    print(f"Median network time: {net:.3f} s | preprocessing + network + reconstruction: {total:.3f} s")
    print(f"Real-time factor (RTF): {total / duration:.3f} (below 1 means faster than audio duration)")
    print("Timing excludes model loading, disk I/O, microphone capture and Whisper.")
    if args.reference:
        clean = read_audio(args.reference)
        if len(clean) != len(audio):
            print("WARNING: reference length differs; metrics use the shared length and assume alignment.")
        for key, value in scores(clean, audio, enhanced).items():
            print(f"{key}: {value:.3f} dB" if np.isfinite(value) else f"{key}: undefined")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
