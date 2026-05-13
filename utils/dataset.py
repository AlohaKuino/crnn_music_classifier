"""PyTorch Dataset for variable-track mel-spectrogram data from MIDI files.

Each sample produces:
  - track_specs: (num_tracks, n_mels, time_frames) — per-instrument spectrograms
  - mix_spec:    (n_mels, time_frames) — combined mix spectrogram
  - num_tracks:  int — how many real tracks (for masking padded ones)
  - label:       int

A custom collate function pads track_specs to the max track count in each batch.
"""

import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset


from utils.features import midi_path_to_melspec


class MidiSpectrogramDataset(Dataset):

    def __init__(self, midi_paths: list[str], labels: list[int], cache_dir: str | None = None):
        self.midi_paths = midi_paths
        self.labels = labels
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.midi_paths)

    def _cache_path(self, idx: int) -> str | None:
        if not self.cache_dir:
            return None
        return os.path.join(self.cache_dir, f"sample_{idx}.pkl")

    def __getitem__(self, idx):
        cache_path = self._cache_path(idx)

        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                track_specs, mix_spec = pickle.load(f)
        else:
            track_specs, mix_spec = midi_path_to_melspec(self.midi_paths[idx])
            if cache_path:
                with open(cache_path, "wb") as f:
                    pickle.dump((track_specs, mix_spec), f)

        track_tensor = torch.from_numpy(np.stack(track_specs, axis=0))  # (num_tracks, n_mels, time)
        mix_tensor = torch.from_numpy(mix_spec)                         # (n_mels, time)
        num_tracks = len(track_specs)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return track_tensor, mix_tensor, num_tracks, label


def collate_fn(batch):
    """Pad track_specs to the max track count in the batch, produce a mask."""
    track_tensors, mix_tensors, num_tracks_list, labels = zip(*batch)

    max_tracks = max(num_tracks_list)
    n_mels = mix_tensors[0].shape[0]
    time_frames = mix_tensors[0].shape[1]

    padded_tracks = torch.zeros(len(batch), max_tracks, n_mels, time_frames)
    track_mask = torch.zeros(len(batch), max_tracks, dtype=torch.bool)

    for i, (tracks, nt) in enumerate(zip(track_tensors, num_tracks_list)):
        padded_tracks[i, :nt] = tracks
        track_mask[i, :nt] = True

    mix_batch = torch.stack(mix_tensors, dim=0)  # (batch, n_mels, time)
    labels_batch = torch.stack(list(labels), dim=0)

    return padded_tracks, mix_batch, track_mask, labels_batch


def build_dataset_from_directory(data_dir: str, cache_dir: str | None = None):
    paths = []
    labels = []

    for label_idx, class_name in enumerate(["dissonant", "consonant"]):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in sorted(os.listdir(class_dir)):
            if fname.endswith((".mid", ".midi")):
                paths.append(os.path.join(class_dir, fname))
                labels.append(label_idx)

    return MidiSpectrogramDataset(paths, labels, cache_dir)
