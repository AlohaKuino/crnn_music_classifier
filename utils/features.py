"""Extract mel-spectrogram features from audio waveforms.

Returns variable-length list of per-track spectrograms + mix spectrogram.
"""

import numpy as np
import librosa

from configs.config import SAMPLE_RATE, N_MELS, HOP_LENGTH, N_FFT, DURATION_SEC


def waveform_to_melspec(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    target_len = int(sr * DURATION_SEC)
    if len(waveform) < target_len:
        waveform = np.pad(waveform, (0, target_len - len(waveform)))
    else:
        waveform = waveform[:target_len]

    mel = librosa.feature.melspectrogram(
        y=waveform, sr=sr, n_mels=N_MELS,
        hop_length=HOP_LENGTH, n_fft=N_FFT,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=80)
    return log_mel.astype(np.float32)


def midi_path_to_melspec(midi_path: str) -> tuple[list[np.ndarray], np.ndarray]:
    """Full pipeline: MIDI file → per-track spectrograms + mix spectrogram.

    Returns:
        track_specs: list of np.ndarray, each shape (n_mels, time_frames)
        mix_spec:    np.ndarray shape (n_mels, time_frames)
    """
    from utils.midi_to_audio import midi_to_multiwaveform
    tracks, mix = midi_to_multiwaveform(midi_path)

    track_specs = [waveform_to_melspec(wf) for wf in tracks]
    mix_spec = waveform_to_melspec(mix)
    return track_specs, mix_spec
