import os
import sys
import pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pathlib import Path

CACHE_DIR = Path("data/processed/cache_synthetic")

def load_mels_from_pkl(p):
    try:
        d = pickle.load(open(p,"rb"))
    except Exception:
        return None
    # ищем массивы размера (n_mels, frames) в словаре или структуре
    arrays = []
    if isinstance(d, dict):
        for v in d.values():
            if hasattr(v, "shape") and len(getattr(v,"shape",())) == 2:
                arrays.append(np.asarray(v, dtype=np.float32))
    elif hasattr(d, "shape") and len(getattr(d,"shape",())) == 2:
        arrays.append(np.asarray(d, dtype=np.float32))
    return arrays

def main():
    sums = []
    counts = 0
    per_file = []
    for p in sorted(CACHE_DIR.glob("*.pkl")):
        arrs = load_mels_from_pkl(p)
        if not arrs:
            continue
        # объединяем все спектрограммы файла в один вектор статистик
        all_vals = np.concatenate([a.ravel() for a in arrs])
        per_file.append((p.name, float(all_vals.mean()), float(all_vals.std()), float(all_vals.min()), float(all_vals.max())))
        sums.append(all_vals)
        counts += 1
    if counts == 0:
        print("No cached files found.")
        return
    all_concat = np.concatenate(sums)
    print("GLOBAL stats:", all_concat.mean(), all_concat.std(), all_concat.min(), all_concat.max())
    print("\nSample files (name, mean, std, min, max):")
    for x in per_file[:20]:
        print(" ", x)

if __name__ == "__main__":
    main()