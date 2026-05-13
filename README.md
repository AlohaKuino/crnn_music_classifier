# CRNN Music Classifier

Binary classifier for MIDI files: **consonant** vs **dissonant**.

Built on the CRNN architecture from [Choi et al. — Convolutional Recurrent Neural Networks for Music Classification](https://arxiv.org/abs/1609.04243), extended with a **shared-weight track encoder** and **attention-based track aggregation** to handle MIDI files with any number of instrument tracks.

## Architecture

```
MIDI file (N tracks)
    |
    v
Sinusoidal Synthesis --> per-track waveforms + mix waveform
    |
    v
Log Mel-Spectrograms (128 mel bands)
    |
    v
SharedCNN (4 layers, shared weights) --> encodes each track + mix
    |
    v
TrackAttention (mix=Query, tracks=Keys) --> weighted track aggregation
    |
    v
Concat(mix_features, attended_features)
    |
    v
GRU (2 layers, 128 hidden) --> temporal summarization
    |
    v
FC --> consonant / dissonant
```

**Key idea**: the same CNN processes every track independently (weight sharing), then an attention mechanism uses the mix channel as a query to determine which tracks matter most. This allows the model to handle any number of tracks without architecture changes.

## Project Structure

```
crnn_music_classifier/
├── configs/
│   └── config.py          # All hyperparameters and paths
├── utils/
│   ├── midi_to_audio.py   # MIDI → waveform (sinusoidal synthesis)
│   ├── features.py        # Waveform → log mel-spectrogram
│   ├── dataset.py         # PyTorch Dataset + variable-track collate
│   └── generate_synthetic.py  # Synthetic MIDI data generator
├── model.py               # SharedCNN + TrackAttention + CRNN
├── train.py               # Training loop with early stopping
├── predict.py             # Single-file inference
├── tools/                 # Diagnostic and analysis scripts
└── requirements.txt
```

## Quick Start

### Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Generate Data & Train

```bash
# Generate synthetic training data (2500 per class)
python -c "from utils.generate_synthetic import generate_dataset; generate_dataset(2500)"

# Train the model
python train.py
```

### Predict

```bash
python predict.py path/to/your/file.mid
```

Output:
```
File: path/to/your/file.mid
Tracks detected: 4
Prediction: consonant
Confidence:
   dissonant: 0.0832 ██
   consonant: 0.9168 ███████████████████████████
```

## Synthetic Data

The generator creates MIDI files with 2-8 tracks:

- **Consonant**: coordinated arrangements — melody, chords, bass, arpeggios, pads — all in the same key and scale
- **Dissonant**: three strategies — pure chromatic clusters, polytonal clashes (tritone-transposed tracks), and mixed (consonant base + dissonant layers)

## Model Details

| Parameter | Value |
|---|---|
| CNN channels | 64 → 128 → 128 → 128 |
| RNN | GRU, 2 layers, 128 hidden |
| Attention hidden | 64 |
| Dropout | 0.3 |
| Optimizer | Adam (lr=1e-3, weight_decay=1e-4) |
| Total parameters | 1,437,442 |

## Test Results

| Metric | Dissonant | Consonant |
|---|---|---|
| Precision | 0.92 | 0.88 |
| Recall | 0.87 | 0.93 |
| F1-score | 0.89 | 0.90 |
| **Accuracy** | | **0.90** |
