import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from predict import predict
from pathlib import Path
from collections import Counter

ROOT = Path("data/synthetic")
classes = ["consonant", "dissonant"]

def main():
    results = []
    for cls in classes:
        folder = ROOT / cls
        for p in sorted(folder.glob("*.mid")):
            r = predict(str(p))
            results.append((cls, r["prediction"]))
    cnt = Counter((gold, pred) for gold, pred in results)
    total = len(results)
    correct = sum(1 for g,p in results if g==p)
    print(f"Total {total}, accuracy={correct/total:.3f}")
    print("Confusion counts:")
    for a in classes:
        for b in classes:
            print(f"  {a} -> {b}: {cnt[(a,b)]}")
if __name__ == "__main__":
    main()