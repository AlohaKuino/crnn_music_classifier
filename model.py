"""CRNN model with shared-weight track encoder and attention pooling.

Handles arbitrary number of MIDI tracks:
  1. SharedCNN: one CNN processes every track independently (shared weights)
  2. The same CNN processes the mix channel
  3. TrackAttention: attention mechanism aggregates per-track features,
     using mix features as the query — "which tracks matter most
     in the context of the overall sound?"
  4. GRU: temporal summarization of the combined representation
  5. FC classifier: consonant / dissonant
"""

import torch
import torch.nn as nn

from configs.config import CNN_CHANNELS, RNN_HIDDEN, RNN_LAYERS, NUM_CLASSES, DROPOUT, N_MELS, ATTENTION_HIDDEN


class SharedCNN(nn.Module):
    """CNN encoder shared across all tracks. Processes one spectrogram at a time."""

    def __init__(self, n_mels: int = N_MELS, cnn_channels: list[int] = CNN_CHANNELS, dropout: float = DROPOUT):
        super().__init__()
        layers = []
        in_ch = 1
        for out_ch in cnn_channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ELU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(dropout),
            ])
            in_ch = out_ch
        self.net = nn.Sequential(*layers)

        self.freq_after_pool = n_mels // (2 ** len(cnn_channels))
        self.feature_dim = cnn_channels[-1] * self.freq_after_pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 1, n_mels, time_frames)
        returns: (batch, feature_dim, time_after_pool)
        """
        out = self.net(x)  # (batch, C, freq', time')
        batch, C, freq, time = out.shape
        out = out.view(batch, C * freq, time)  # (batch, feature_dim, time')
        return out


class TrackAttention(nn.Module):
    """Attention mechanism that weights track contributions.

    Query: mix features (what does the overall sound look like?)
    Keys/Values: per-track features (what does each instrument contribute?)

    Produces a weighted combination of track features at each time step.
    Tracks marked as padding in the mask get attention weight = 0.
    """

    def __init__(self, feature_dim: int, hidden_dim: int = ATTENTION_HIDDEN):
        super().__init__()
        self.query_proj = nn.Linear(feature_dim, hidden_dim)
        self.key_proj = nn.Linear(feature_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(
        self,
        track_features: torch.Tensor,
        mix_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        track_features: (batch, max_tracks, feature_dim, time')
        mix_features:   (batch, feature_dim, time')
        mask:           (batch, max_tracks) — True for real tracks

        returns: (batch, feature_dim, time') — weighted sum of track features
        """
        batch, max_tracks, feat_dim, time = track_features.shape

        # Reshape for attention computation: work per time step
        # track: (batch, time, max_tracks, feat_dim)
        track_feat = track_features.permute(0, 3, 1, 2)
        # mix: (batch, time, feat_dim)
        mix_feat = mix_features.permute(0, 2, 1)

        # Project to attention space
        Q = self.query_proj(mix_feat)            # (batch, time, hidden)
        K = self.key_proj(track_feat)            # (batch, time, max_tracks, hidden)

        # Attention scores: dot product of query with each key
        # Q: (batch, time, 1, hidden) @ K^T: (batch, time, hidden, max_tracks)
        scores = torch.matmul(Q.unsqueeze(2), K.transpose(-1, -2)).squeeze(2)
        # scores: (batch, time, max_tracks)
        scores = scores / self.scale

        # Mask out padded tracks: set their scores to -inf before softmax
        # mask: (batch, max_tracks) → (batch, 1, max_tracks) for broadcasting
        mask_expanded = mask.unsqueeze(1).expand_as(scores)
        scores = scores.masked_fill(~mask_expanded, float("-inf"))

        weights = torch.softmax(scores, dim=-1)  # (batch, time, max_tracks)
        # Handle case where all tracks are masked (shouldn't happen, but safety)
        weights = weights.nan_to_num(0.0)

        # Weighted sum: (batch, time, max_tracks) @ (batch, time, max_tracks, feat_dim)
        aggregated = torch.matmul(weights.unsqueeze(2), track_feat).squeeze(2)
        # aggregated: (batch, time, feat_dim)

        return aggregated.permute(0, 2, 1)  # (batch, feat_dim, time)


class CRNN(nn.Module):

    def __init__(
        self,
        n_mels: int = N_MELS,
        cnn_channels: list[int] = CNN_CHANNELS,
        rnn_hidden: int = RNN_HIDDEN,
        rnn_layers: int = RNN_LAYERS,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT,
        attention_hidden: int = ATTENTION_HIDDEN,
    ):
        super().__init__()

        self.shared_cnn = SharedCNN(n_mels, cnn_channels, dropout)
        feat_dim = self.shared_cnn.feature_dim

        self.track_attention = TrackAttention(feat_dim, attention_hidden)

        # RNN input: concatenation of mix features + attention-aggregated track features
        self.rnn = nn.GRU(
            input_size=feat_dim * 2,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            dropout=dropout if rnn_layers > 1 else 0,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_hidden, num_classes),
        )

    def forward(
        self,
        track_specs: torch.Tensor,
        mix_spec: torch.Tensor,
        track_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        track_specs: (batch, max_tracks, n_mels, time_frames)
        mix_spec:    (batch, n_mels, time_frames)
        track_mask:  (batch, max_tracks) — True where track is real

        returns: (batch, num_classes) logits
        """
        batch, max_tracks, n_mels, time_frames = track_specs.shape

        # --- Encode each track through shared CNN ---
        # Reshape all tracks into one big batch: (batch * max_tracks, 1, n_mels, time)
        all_tracks = track_specs.view(batch * max_tracks, 1, n_mels, time_frames)
        all_track_features = self.shared_cnn(all_tracks)  # (batch*max_tracks, feat_dim, time')
        feat_dim = all_track_features.shape[1]
        time_pooled = all_track_features.shape[2]

        # Reshape back: (batch, max_tracks, feat_dim, time')
        track_features = all_track_features.view(batch, max_tracks, feat_dim, time_pooled)

        # --- Encode mix channel ---
        mix_input = mix_spec.unsqueeze(1)  # (batch, 1, n_mels, time)
        mix_features = self.shared_cnn(mix_input)  # (batch, feat_dim, time')

        # --- Attention aggregation ---
        attended = self.track_attention(track_features, mix_features, track_mask)
        # attended: (batch, feat_dim, time')

        # --- Concatenate mix + attended track features ---
        combined = torch.cat([mix_features, attended], dim=1)  # (batch, feat_dim*2, time')

        # --- RNN ---
        # Reshape: (batch, time', feat_dim*2)
        rnn_input = combined.permute(0, 2, 1)
        rnn_out, _ = self.rnn(rnn_input)
        last_hidden = rnn_out[:, -1, :]

        logits = self.classifier(last_hidden)
        return logits
