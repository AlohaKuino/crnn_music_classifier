"""Tests for dataset and collate function."""

import torch

from utils.dataset import collate_fn


def _make_sample(num_tracks, n_mels=128, time_frames=216, label=0):
    track_tensor = torch.randn(num_tracks, n_mels, time_frames)
    mix_tensor = torch.randn(n_mels, time_frames)
    return track_tensor, mix_tensor, num_tracks, torch.tensor(label, dtype=torch.long)


def test_collate_fn_padding():
    batch = [_make_sample(2, label=0), _make_sample(5, label=1)]
    tracks, mix, mask, labels = collate_fn(batch)

    assert tracks.shape[0] == 2
    assert tracks.shape[1] == 5  # padded to max
    assert mask.shape == (2, 5)
    assert mask[0, :2].all() and not mask[0, 2:].any()
    assert mask[1, :5].all()


def test_collate_fn_labels():
    batch = [_make_sample(3, label=0), _make_sample(3, label=1)]
    _, _, _, labels = collate_fn(batch)
    assert labels.tolist() == [0, 1]


def test_collate_fn_single_sample():
    batch = [_make_sample(4, label=1)]
    tracks, mix, mask, labels = collate_fn(batch)
    assert tracks.shape == (1, 4, 128, 216)
    assert mask.all()
