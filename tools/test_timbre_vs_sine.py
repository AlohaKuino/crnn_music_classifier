import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pretty_midi
import torch

from utils.midi_to_audio import midi_to_multiwaveform
from utils.features import waveform_to_melspec
from model import CRNN
from configs.config import BEST_MODEL_PATH, CLASS_NAMES

SR = 22050

def synth_sines_per_instrument(midi_path, sr=SR):
    pm = pretty_midi.PrettyMIDI(midi_path)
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
            # simple AR envelope
            env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (end-start - np.arange(end-start))/ (0.02*sr))
            track[start:end] += amp * env * np.sin(2 * np.pi * f * t)
        # normalize per-track
        if np.max(np.abs(track)) > 0:
            track = track / np.max(np.abs(track))
        tracks.append(track)
    mix = np.sum(tracks, axis=0) if tracks else np.zeros(n, dtype=np.float32)
    if np.max(np.abs(mix))>0:
        mix = mix / np.max(np.abs(mix))
    return tracks, mix

def lowpass_fft(x, sr=SR, cutoff=3000):
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0/sr)
    X[freqs > cutoff] = 0
    y = np.fft.irfft(X, n=len(x))
    return y

def to_melspec_for_model(tracks, mix, sr=SR):
    # produce mel-specs compatible with model: waveform_to_melspec returns (n_mels, frames)
    track_specs = [waveform_to_melspec(t, sr=sr) for t in tracks]
    mix_spec = waveform_to_melspec(mix, sr=sr)
    return track_specs, mix_spec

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
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = CRNN()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device).eval()

    # original synth
    try:
        tracks0, mix0 = midi_to_multiwaveform(midi_path)
    except Exception as e:
        print("midi_to_multiwaveform failed:", e)
        tracks0, mix0 = [], np.zeros(1, dtype=np.float32)

    # pure sines
    tracks_sine, mix_sine = synth_sines_per_instrument(midi_path, sr=SR)

    # filter mix
    mix_lp = lowpass_fft(mix0, sr=SR, cutoff=3000)

    # to melspec
    ts0, ms0 = to_melspec_for_model(tracks0, mix0, sr=SR)
    ts_s, ms_s = to_melspec_for_model(tracks_sine, mix_sine, sr=SR)
    ts_lp, ms_lp = to_melspec_for_model(tracks0, mix_lp, sr=SR)

    print("Original synth ->", dict(zip(CLASS_NAMES, infer(ts0, ms0, model, device))))
    print("Pure sines    ->", dict(zip(CLASS_NAMES, infer(ts_s, ms_s, model, device))))
    print("Lowpass mix   ->", dict(zip(CLASS_NAMES, infer(ts_lp, ms_lp, model, device))))

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 test_timbre_vs_sine.py <midi>")
        sys.exit(1)
    main(sys.argv[1])