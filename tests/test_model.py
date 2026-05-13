"""Tests for the CRNN model architecture."""

import torch
import pytest
from model import CRNN


@pytest.fixture
def model():
    return CRNN()


def test_model_output_shape(model):
    batch, max_tracks, n_mels, time_frames = 2, 4, 128, 216
    track_specs = torch.randn(batch, max_tracks, n_mels, time_frames)
    mix_spec = torch.randn(batch, n_mels, time_frames)
    track_mask = torch.ones(batch, max_tracks, dtype=torch.bool)

    logits = model(track_specs, mix_spec, track_mask)
    assert logits.shape == (batch, 2)


def test_variable_track_count(model):
    batch, n_mels, time_frames = 1, 128, 216

    for num_tracks in [1, 3, 8, 16]:
        track_specs = torch.randn(batch, num_tracks, n_mels, time_frames)
        mix_spec = torch.randn(batch, n_mels, time_frames)
        track_mask = torch.ones(batch, num_tracks, dtype=torch.bool)

        logits = model(track_specs, mix_spec, track_mask)
        assert logits.shape == (batch, 2)


def test_masking_ignores_padded_tracks(model):
    batch, max_tracks, n_mels, time_frames = 1, 4, 128, 216
    track_specs = torch.randn(batch, max_tracks, n_mels, time_frames)
    mix_spec = torch.randn(batch, n_mels, time_frames)

    mask_all = torch.ones(batch, max_tracks, dtype=torch.bool)
    mask_partial = torch.tensor([[True, True, False, False]])

    logits_all = model(track_specs, mix_spec, mask_all)
    logits_partial = model(track_specs, mix_spec, mask_partial)

    assert logits_all.shape == logits_partial.shape == (batch, 2)
    assert not torch.allclose(logits_all, logits_partial, atol=1e-3)


def test_output_is_finite(model):
    track_specs = torch.randn(2, 3, 128, 216)
    mix_spec = torch.randn(2, 128, 216)
    track_mask = torch.ones(2, 3, dtype=torch.bool)

    logits = model(track_specs, mix_spec, track_mask)
    assert torch.isfinite(logits).all()
