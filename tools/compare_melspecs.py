import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import torch
import pretty_midi

from utils.midi_to_audio import midi_to_multiwaveform
from utils.features import waveform_to_melspec
from model import CRNN
from configs.config import BEST_MODEL_PATH, CLASS_NAMES

SR = 22050

def synth_sines_per_instrument(pm, sr=SR):
    dur = pm.get_end_time()
    n = int(dur * sr) + 1
    tracks = []
    for inst in pm.instruments:
        track = np.zeros(n, dtype=np.float32)
        for note in inst.notes:
            start = int(note.start * sr)
            end = int(note.end * sr)
            if end <= start:
                continue
            t = np.arange(end - start) / sr
            f = pretty_midi.note_number_to_hz(note.pitch)
            amp = (note.velocity / 127.0)
            env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (end-start - np.arange(end-start))/ (0.02*sr))
            track[start:end] += amp * env * np.sin(2 * np.pi * f * t)
        if np.max(np.abs(track)) > 0:
            track = track / np.max(np.abs(track))
        tracks.append(track)
    mix = np.sum(tracks, axis=0) if tracks else np.zeros(n, dtype=np.float32)
    if np.max(np.abs(mix))>0:
        mix = mix / np.max(np.abs(mix))
    return tracks, mix

def stats_and_save(spec, path):
    s = np.asarray(spec, dtype=np.float32)
    info = {"shape": s.shape, "mean": float(s.mean()), "std": float(s.std()), "min": float(s.min()), "max": float(s.max())}
    plt.figure(figsize=(6,3))
    plt.imshow(s, origin="lower", aspect="auto", cmap="magma")
    plt.colorbar()
    plt.title(os.path.basename(path))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return info

def infer(track_specs, mix_spec, model, device):
    track_specs = [np.asarray(t, dtype=np.float32) for t in track_specs]
    mix_spec = np.asarray(mix_spec, dtype=np.float32)
    track_tensor = torch.from_numpy(np.stack(track_specs, axis=0)).unsqueeze(0).to(device)
    mix_tensor = torch.from_numpy(mix_spec).unsqueeze(0).to(device)
    track_mask = torch.ones(1, len(track_specs), dtype=torch.bool, device=device)
    with torch.no_grad():
        logits = model(track_tensor, mix_tensor, track_mask)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return probs

def main(midi_path):
    import pretty_midi
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = CRNN()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device).eval()

    pm = pretty_midi.PrettyMIDI(midi_path)

    # original synth
    tracks0, mix0 = midi_to_multiwaveform(midi_path)

    # sines
    tracks_sine, mix_sine = synth_sines_per_instrument(pm, sr=SR)

    # lowpass (simple FFT)
    def lowpass(x, cutoff=3000):
        X = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), 1.0/SR)
        X[freqs > cutoff] = 0
        return np.fft.irfft(X, n=len(x))

    mix_lp = lowpass(mix0, cutoff=3000)

    # to melspec
    ts0 = [waveform_to_melspec(t, sr=SR) for t in tracks0]
    ms0 = waveform_to_melspec(mix0, sr=SR)
    ts_s = [waveform_to_melspec(t, sr=SR) for t in tracks_sine]
    ms_s = waveform_to_melspec(mix_sine, sr=SR)
    ts_lp = [waveform_to_melspec(t, sr=SR) for t in tracks0]
    ms_lp = waveform_to_melspec(mix_lp, sr=SR)

    os.makedirs("tools/compare_out", exist_ok=True)
    info = {}
    info['original_mix'] = stats_and_save(ms0, "tools/compare_out/original_mix.png")
    info['sine_mix'] = stats_and_save(ms_s, "tools/compare_out/sine_mix.png")
    info['lowpass_mix'] = stats_and_save(ms_lp, "tools/compare_out/lowpass_mix.png")

    print("MEL STATS:")
    for k,v in info.items():
        print(f" {k}: {v}")

    print("\nModel predictions:")
    print(" Original synth ->", dict(zip(CLASS_NAMES, infer(ts0, ms0, model, device))))
    print(" Pure sines    ->", dict(zip(CLASS_NAMES, infer(ts_s, ms_s, model, device))))
    print(" Lowpass mix   ->", dict(zip(CLASS_NAMES, infer(ts_lp, ms_lp, model, device))))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 tools/compare_melspecs.py <midi>")
        sys.exit(1)
    main(sys.argv[1])