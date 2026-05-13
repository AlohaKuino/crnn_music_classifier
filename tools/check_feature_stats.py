import os
import sys
import pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.features import midi_path_to_melspec

def inspect_cache(sample_pkl):
    with open(sample_pkl, "rb") as f:
        data = pickle.load(f)
    # попробуйте найти ключи с mel-спектрограммами — печатаем все массивы
    for k,v in (data.items() if isinstance(data, dict) else []):
        if hasattr(v, "shape"):
            print("cache", k, getattr(v, "shape", None), np.asarray(v).mean(), np.asarray(v).std(), np.asarray(v).min(), np.asarray(v).max())

def inspect_infer(midi_path):
    tracks, mix = midi_path_to_melspec(midi_path)
    import numpy as np
    for i, t in enumerate(tracks):
        a = np.asarray(t)
        print("infer track", i, a.shape, a.mean(), a.std(), a.min(), a.max())
    a = np.asarray(mix)
    print("infer mix", a.shape, a.mean(), a.std(), a.min(), a.max())

if __name__=="__main__":
    # укажите любой .pkl из processed/cache_synthetic и midi путь
    sample_pkl = "data/processed/cache_synthetic/sample_0.pkl"
    midi = "data/synthetic/consonant/consonant_0000.mid"
    inspect_cache(sample_pkl)
    inspect_infer(midi)