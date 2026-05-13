import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Audio parameters
SAMPLE_RATE = 22050
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048
DURATION_SEC = 5.0

# Model parameters
NUM_CLASSES = 2
CNN_CHANNELS = [64, 128, 128, 128]
RNN_HIDDEN = 128
RNN_LAYERS = 2
DROPOUT = 0.3
ATTENTION_HIDDEN = 64

# Training parameters
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
PATIENCE = 7

# Paths
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
DATA_SYNTHETIC = os.path.join(BASE_DIR, "data", "synthetic")
MODEL_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_crnn.pth")

CLASS_NAMES = ["dissonant", "consonant"]
