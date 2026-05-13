import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pretty_midi
from utils.midi_to_audio import midi_to_multiwaveform

def inspect_midi(midi_path):
    print("File:", midi_path)
    pm = pretty_midi.PrettyMIDI(midi_path)
    for idx, inst in enumerate(pm.instruments):
        pitches = [n.pitch for n in inst.notes]
        vels = [n.velocity for n in inst.notes]
        if pitches:
            print(f"Inst {idx}: program={inst.program}, is_drum={inst.is_drum}, notes={len(pitches)}, pitch_range=({min(pitches)}-{max(pitches)}), vel_mean={np.mean(vels):.1f}")
        else:
            print(f"Inst {idx}: program={inst.program}, is_drum={inst.is_drum}, notes=0")

    # synth -> time-domain tracks
    try:
        tracks, mix = midi_to_multiwaveform(midi_path)
    except Exception as e:
        print("midi_to_multiwaveform failed:", e)
        return

    # try to get sample rate if available
    sr = None
    try:
        from utils.midi_to_audio import SAMPLE_RATE
        sr = SAMPLE_RATE
    except Exception:
        sr = 22050

    def spec_stats(x):
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return {}
        rms = float(np.sqrt(np.mean(x**2)))
        # FFT centroid and flatness
        X = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), 1.0/sr)
        mag = X + 1e-12
        centroid = float((freqs * mag).sum() / mag.sum())
        flatness = float(np.exp(np.mean(np.log(mag + 1e-12))) / (np.mean(mag) + 1e-12))
        return {"rms": rms, "centroid": centroid, "flatness": flatness, "max": float(np.max(np.abs(x)))}

    print(f"\nAssumed sr = {sr}\n")
    for i, tr in enumerate(tracks):
        s = spec_stats(tr)
        print(f"Track {i}: rms={s.get('rms',0):.6f}, max={s.get('max',0):.6f}, centroid={s.get('centroid',0):.1f} Hz, flatness={s.get('flatness',0):.4f}")
    s_mix = spec_stats(mix)
    print(f"Mix   : rms={s_mix.get('rms',0):.6f}, max={s_mix.get('max',0):.6f}, centroid={s_mix.get('centroid',0):.1f} Hz, flatness={s_mix.get('flatness',0):.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 inspect_timbre.py <file.mid>")
        sys.exit(1)
    inspect_midi(sys.argv[1])