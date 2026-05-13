import sys
from collections import Counter
import pretty_midi

DISSONANT_INTERVALS = {1, 2, 6}  # полутона: м.секунда, м./мл.секунда (2), тритон (6)

def minimal_interval(a, b):
    d = abs(a - b) % 12
    return min(d, 12 - d)

def analyze(midi_path):
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = []
    for inst_idx, inst in enumerate(pm.instruments):
        for n in inst.notes:
            notes.append((n.start, n.end, n.pitch, inst_idx))
    if not notes:
        print("No notes found.")
        return
    times = sorted({t for n in notes for t in (n[0], n[1])})
    dissonant_events = []
    interval_counts = Counter()
    for i in range(len(times)-1):
        t = (times[i] + times[i+1]) / 2.0
        active = [p for (s,e,p,idx) in notes if s <= t < e]
        if len(active) < 2:
            continue
        # all pairwise intervals
        for i1 in range(len(active)):
            for i2 in range(i1+1, len(active)):
                iv = minimal_interval(active[i1], active[i2])
                interval_counts[iv] += 1
                if iv in DISSONANT_INTERVALS:
                    dissonant_events.append((t, active[i1], active[i2], iv))
    print(f"Total overlapping intervals counted: {sum(interval_counts.values())}")
    print("Top intervals (semitones -> count):")
    for iv, cnt in interval_counts.most_common(10):
        print(f"  {iv:2d} -> {cnt}")
    if dissonant_events:
        print("\nExamples of dissonant overlaps (time, pitch1, pitch2, interval):")
        for ev in dissonant_events[:20]:
            print(f"  {ev[0]:.3f}s: {ev[1]} vs {ev[2]} -> {ev[3]} semitones")
    else:
        print("\nNo flagged dissonant intervals found (by simple rule).")
    # summary per instrument
    inst_counts = Counter()
    for s,e,p,idx in notes:
        inst_counts[idx] += 1
    print("\nNotes per instrument:")
    for idx, cnt in inst_counts.items():
        print(f"  instrument {idx}: {cnt} notes")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 diag_midi_intervals.py <file.mid>")
        sys.exit(1)
    analyze(sys.argv[1])