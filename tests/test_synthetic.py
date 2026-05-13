"""Tests for synthetic MIDI generation."""

import os
import pretty_midi
import pytest

from utils.generate_synthetic import generate_consonant_midi, generate_dissonant_midi


@pytest.fixture
def tmp_midi(tmp_path):
    return str(tmp_path / "test.mid")


def test_consonant_midi_creates_file(tmp_midi):
    generate_consonant_midi(tmp_midi)
    assert os.path.exists(tmp_midi)
    midi = pretty_midi.PrettyMIDI(tmp_midi)
    assert 2 <= len(midi.instruments) <= 8


def test_dissonant_midi_creates_file(tmp_midi):
    generate_dissonant_midi(tmp_midi)
    assert os.path.exists(tmp_midi)
    midi = pretty_midi.PrettyMIDI(tmp_midi)
    assert 2 <= len(midi.instruments) <= 8


def test_consonant_notes_in_valid_range(tmp_midi):
    generate_consonant_midi(tmp_midi)
    midi = pretty_midi.PrettyMIDI(tmp_midi)
    for inst in midi.instruments:
        for note in inst.notes:
            assert 0 <= note.pitch <= 127
            assert note.end > note.start


def test_dissonant_notes_in_valid_range(tmp_midi):
    generate_dissonant_midi(tmp_midi)
    midi = pretty_midi.PrettyMIDI(tmp_midi)
    for inst in midi.instruments:
        for note in inst.notes:
            assert 0 <= note.pitch <= 127
            assert note.end > note.start
