import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from configs.config import BEST_MODEL_PATH, CLASS_NAMES
from model import CRNN
from utils.features import midi_path_to_melspec

def run_model(track_specs, mix_spec, model, device):
    track_tensor = torch.from_numpy(np.stack(track_specs, axis=0)).unsqueeze(0).to(device)
    mix_tensor = torch.from_numpy(mix_spec).unsqueeze(0).to(device)
    track_mask = torch.ones(1, len(track_specs), dtype=torch.bool, device=device)
    with torch.no_grad():
        logits = model(track_tensor, mix_tensor, track_mask)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return probs

def ablate(midi_path, model_path=BEST_MODEL_PATH):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = CRNN()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device).eval()

    track_specs, mix_spec = midi_path_to_melspec(midi_path)
    track_specs = [np.asarray(t) for t in track_specs]
    mix_spec = np.asarray(mix_spec)

    print("Original: num_tracks=", len(track_specs))
    probs = run_model(track_specs, mix_spec, model, device)
    print(" ALL  ->", {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))})

    # each single track (mix kept as original)
    for i in range(len(track_specs)):
        probs = run_model([track_specs[i]], mix_spec, model, device)
        print(f" Track {i} only (mix kept):", {CLASS_NAMES[j]: float(probs[j]) for j in range(len(CLASS_NAMES))})
        # also try mix replaced by that track
        probs2 = run_model([track_specs[i]], track_specs[i], model, device)
        print(f" Track {i} only (mix = track):", {CLASS_NAMES[j]: float(probs2[j]) for j in range(len(CLASS_NAMES))})

    # zero out one track at a time
    zero = np.zeros_like(track_specs[0])
    for i in range(len(track_specs)):
        copies = [t.copy() for t in track_specs]
        copies[i] = zero
        probs = run_model(copies, mix_spec, model, device)
        print(f" Zeroed track {i} ->", {CLASS_NAMES[j]: float(probs[j]) for j in range(len(CLASS_NAMES))})

    # swap track order
    if len(track_specs) > 1:
        swapped = track_specs[::-1]
        probs = run_model(swapped, mix_spec, model, device)
        print(" Swapped order ->", {CLASS_NAMES[j]: float(probs[j]) for j in range(len(CLASS_NAMES))})

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 ablate_tracks_predict.py <midi_file>")
        sys.exit(1)
    ablate(sys.argv[1])