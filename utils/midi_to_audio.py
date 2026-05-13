"""Synthesize audio from MIDI using simple sinusoidal synthesis.

Returns a variable number of per-track waveforms plus a mix channel.
No upper limit on tracks — every non-drum instrument gets its own channel.
"""

import numpy as np
import pretty_midi

from configs.config import SAMPLE_RATE, DURATION_SEC


def _synthesize_notes(notes, sr: int, total_samples: int, t: np.ndarray) -> np.ndarray:
    waveform = np.zeros(total_samples, dtype=np.float32)
    for note in notes:
        start_sample = int(note.start * sr)
        end_sample = min(int(note.end * sr), total_samples)
        if start_sample >= total_samples or end_sample <= start_sample:
            continue

        freq = pretty_midi.note_number_to_hz(note.pitch)
        velocity = note.velocity / 127.0
        note_t = t[start_sample:end_sample] - t[start_sample]
        note_duration = note_t[-1] if len(note_t) > 0 else 1.0

        envelope = np.exp(-3.0 * note_t / max(note_duration, 0.01))
        sine = np.sin(2 * np.pi * freq * note_t)
        waveform[start_sample:end_sample] += velocity * envelope * sine

    return waveform


def _normalize(waveform: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = waveform / peak
    return waveform


def midi_to_multiwaveform(
    midi_path: str,
    sr: int = SAMPLE_RATE,
    duration: float = DURATION_SEC,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert a multi-track MIDI to per-track waveforms + mix.

    Returns:
        tracks: list of np.ndarray, each shape (samples,) — one per instrument
        mix:    np.ndarray shape (samples,) — sum of all instruments
    """
    midi = pretty_midi.PrettyMIDI(midi_path)
    total_samples = int(sr * duration)
    t = np.arange(total_samples) / sr

    instruments = [inst for inst in midi.instruments if not inst.is_drum and len(inst.notes) > 0]
    instruments.sort(key=lambda inst: len(inst.notes), reverse=True)

    tracks = []
    mix = np.zeros(total_samples, dtype=np.float32)

    for inst in instruments:
        wf = _synthesize_notes(inst.notes, sr, total_samples, t)
        mix += wf
        tracks.append(_normalize(wf))

    mix = _normalize(mix)

    if not tracks:
        tracks = [np.zeros(total_samples, dtype=np.float32)]

    return tracks, mix
