"""Tests for feature extraction pipeline."""

import numpy as np

from utils.generate_synthetic import generate_consonant_midi
from utils.features import waveform_to_melspec, midi_path_to_melspec
from configs.config import N_MELS


def test_waveform_to_melspec_shape():
    waveform = np.random.randn(22050 * 5).astype(np.float32)
    spec = waveform_to_melspec(waveform)
    assert spec.shape[0] == N_MELS
    assert spec.ndim == 2


def test_waveform_to_melspec_pads_short_input():
    waveform = np.random.randn(22050).astype(np.float32)
    spec = waveform_to_melspec(waveform)
    assert spec.shape[0] == N_MELS


def test_midi_path_to_melspec(tmp_path):
    midi_path = str(tmp_path / "test.mid")
    generate_consonant_midi(midi_path)

    track_specs, mix_spec = midi_path_to_melspec(midi_path)
    assert isinstance(track_specs, list)
    assert len(track_specs) >= 1
    assert mix_spec.shape[0] == N_MELS
    for ts in track_specs:
        assert ts.shape == mix_spec.shape
