import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from predict import predict
from pathlib import Path

ROOT = Path("data/synthetic/consonant")

def main():
    rows = []
    for p in sorted(ROOT.glob("*.mid")):
        r = predict(str(p))
        pred = r["prediction"]
        conf = r["confidence"].get("dissonant", 0.0)
        if pred == "dissonant":
            rows.append((p.name, conf))
    rows.sort(key=lambda x: -x[1])  # наиболее уверенные false negatives сверху
    print(f"Found {len(rows)} consonant->dissonant files:")
    for name,conf in rows[:200]:
        print(f"{name}\t{conf:.4f}")

if __name__ == "__main__":
    main()