"""Inference script: classify a MIDI file as consonant or dissonant."""

import os
import sys
import argparse

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import BEST_MODEL_PATH, CLASS_NAMES
from model import CRNN
from utils.features import midi_path_to_melspec


def predict(midi_path: str, model_path: str = BEST_MODEL_PATH) -> dict:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = CRNN()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    track_specs, mix_spec = midi_path_to_melspec(midi_path)

    track_tensor = torch.from_numpy(np.stack(track_specs, axis=0)).unsqueeze(0).to(device)
    mix_tensor = torch.from_numpy(mix_spec).unsqueeze(0).to(device)
    num_tracks = len(track_specs)
    track_mask = torch.ones(1, num_tracks, dtype=torch.bool, device=device)

    with torch.no_grad():
        logits = model(track_tensor, mix_tensor, track_mask)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    predicted_idx = int(np.argmax(probs))
    return {
        "file": midi_path,
        "num_tracks": num_tracks,
        "prediction": CLASS_NAMES[predicted_idx],
        "confidence": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
    }


def main():
    parser = argparse.ArgumentParser(description="Classify MIDI file as consonant/dissonant")
    parser.add_argument("midi_file", help="Path to .mid/.midi file")
    parser.add_argument("--model", default=BEST_MODEL_PATH, help="Path to trained model")
    args = parser.parse_args()

    if not os.path.exists(args.midi_file):
        print(f"Error: file not found: {args.midi_file}")
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f"Error: model not found: {args.model}")
        print("Run train.py first to train the model.")
        sys.exit(1)

    result = predict(args.midi_file, args.model)
    print(f"\nFile: {result['file']}")
    print(f"Tracks detected: {result['num_tracks']}")
    print(f"Prediction: {result['prediction']}")
    print("Confidence:")
    for cls, prob in result["confidence"].items():
        bar = "█" * int(prob * 30)
        print(f"  {cls:>10s}: {prob:.4f} {bar}")


if __name__ == "__main__":
    main()
