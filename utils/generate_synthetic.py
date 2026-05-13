"""Generate synthetic multi-track MIDI files for consonant/dissonant classification.

Generates files with 2–8 tracks to train the variable-track architecture.
Consonant: coordinated multi-track arrangements in consistent keys.
Dissonant: conflicting tracks, chromatic clusters, polytonal collisions.
"""

import os
import random

import pretty_midi

from configs.config import DATA_SYNTHETIC


MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]
PENTATONIC = [0, 2, 4, 7, 9]
BLUES_SCALE = [0, 3, 5, 6, 7, 10]

CONSONANT_CHORD_TYPES = [
    [0, 4, 7], [0, 3, 7], [0, 4, 7, 11], [0, 3, 7, 10],
    [0, 5, 7], [0, 7, 12], [0, 4, 7, 9],
]

DISSONANT_CHORD_TYPES = [
    [0, 1, 6], [0, 1, 2], [0, 1, 11], [0, 1, 2, 3],
    [0, 1, 6, 7], [0, 4, 8, 11], [0, 1, 5, 6],
]

GM_MELODIC = [0, 1, 2, 4, 5, 6, 11, 24, 25, 26, 40, 41, 42, 56, 57, 60, 65, 68, 73]
GM_CHORDAL = [0, 1, 2, 4, 5, 6, 24, 25, 26, 46, 48]
GM_BASS = [32, 33, 34, 35, 36, 37, 38, 39, 43]
GM_PAD = [48, 49, 50, 51, 52, 53, 54, 55, 88, 89, 90, 91, 92, 94, 95]
GM_STRINGS = [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


def _make_instrument(program: int) -> pretty_midi.Instrument:
    return pretty_midi.Instrument(program=program)


def _add_notes(inst, pitches_times: list[tuple[int, float, float, int]]):
    for pitch, start, end, vel in pitches_times:
        if 0 <= pitch <= 127 and end > start:
            inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start, end=end))


# ===== Consonant track generators =====

def _consonant_melody(root, scale, dur):
    inst = _make_instrument(random.choice(GM_MELODIC))
    t, base = 0.0, root + 60
    while t < dur:
        pitch = base + random.choice(scale) + random.choice([0, 12])
        nd = random.uniform(0.2, 0.6)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(70, 110))])
        t += nd + random.uniform(0.0, 0.15)
    return inst


def _consonant_chords(root, scale, dur):
    inst = _make_instrument(random.choice(GM_CHORDAL))
    t, base = 0.0, root + 48
    degrees = [i for i in range(len(scale)) if i < 6]
    while t < dur:
        chord_root = base + scale[random.choice(degrees)]
        chord = random.choice(CONSONANT_CHORD_TYPES)
        cd = random.uniform(0.4, 1.0)
        vel = random.randint(50, 90)
        for iv in chord:
            _add_notes(inst, [(chord_root + iv, t, min(t + cd, dur), vel)])
        t += cd
    return inst


def _consonant_bass(root, scale, dur):
    inst = _make_instrument(random.choice(GM_BASS))
    t, base = 0.0, root + 36
    bass_deg = [0, 2, 4] if len(scale) > 4 else [0, 2]
    while t < dur:
        pitch = base + scale[random.choice(bass_deg)]
        nd = random.uniform(0.3, 0.8)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(60, 100))])
        t += nd
    return inst


def _consonant_arpeggio(root, scale, dur):
    inst = _make_instrument(random.choice(GM_MELODIC))
    t, base = 0.0, root + 60
    chord = random.choice(CONSONANT_CHORD_TYPES)
    while t < dur:
        chord_root = scale[random.choice([0, 2, 4]) if len(scale) > 4 else 0]
        for iv in chord:
            pitch = base + chord_root + iv
            nd = random.uniform(0.1, 0.25)
            _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(50, 85))])
            t += nd
        t += random.uniform(0.0, 0.2)
    return inst


def _consonant_pad(root, scale, dur):
    inst = _make_instrument(random.choice(GM_PAD))
    t, base = 0.0, root + 48
    while t < dur:
        chord_root = base + scale[random.choice([0, 2, 4]) if len(scale) > 4 else 0]
        chord = random.choice([[0, 4, 7], [0, 3, 7]])
        cd = random.uniform(1.0, 2.5)
        vel = random.randint(40, 70)
        for iv in chord:
            _add_notes(inst, [(chord_root + iv, t, min(t + cd, dur), vel)])
        t += cd
    return inst


def _consonant_counter_melody(root, scale, dur):
    inst = _make_instrument(random.choice(GM_STRINGS))
    t, base = 0.0, root + 55
    while t < dur:
        pitch = base + random.choice(scale)
        nd = random.uniform(0.3, 0.7)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(55, 85))])
        t += nd + random.uniform(0.05, 0.2)
    return inst


def _consonant_high_melody(root, scale, dur):
    inst = _make_instrument(random.choice(GM_MELODIC))
    t, base = 0.0, root + 72
    while t < dur:
        pitch = base + random.choice(scale)
        nd = random.uniform(0.15, 0.4)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(50, 80))])
        t += nd + random.uniform(0.1, 0.3)
    return inst


def _consonant_bass_octave(root, scale, dur):
    inst = _make_instrument(random.choice(GM_BASS))
    t, base = 0.0, root + 36
    while t < dur:
        pitch = base + scale[random.choice([0, 4]) if len(scale) > 4 else 0]
        nd = random.uniform(0.2, 0.5)
        vel = random.randint(50, 80)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), vel)])
        _add_notes(inst, [(pitch + 12, t, min(t + nd, dur), vel - 10)])
        t += nd
    return inst


CONSONANT_GENERATORS = [
    _consonant_melody, _consonant_chords, _consonant_bass, _consonant_arpeggio,
    _consonant_pad, _consonant_counter_melody, _consonant_high_melody, _consonant_bass_octave,
]


# ===== Dissonant track generators =====

def _dissonant_random_melody(root, dur):
    inst = _make_instrument(random.choice(GM_MELODIC))
    t = 0.0
    while t < dur:
        pitch = random.randint(40, 96)
        nd = random.uniform(0.05, 0.4)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(80, 127))])
        t += nd + random.uniform(0.0, 0.1)
    return inst


def _dissonant_cluster_chords(root, dur):
    inst = _make_instrument(random.choice(GM_CHORDAL))
    t = 0.0
    while t < dur:
        chord_root = random.randint(36, 78)
        chord = random.choice(DISSONANT_CHORD_TYPES)
        cd = random.uniform(0.15, 0.6)
        vel = random.randint(70, 127)
        for iv in chord:
            _add_notes(inst, [(chord_root + iv, t, min(t + cd, dur), vel)])
        t += cd
    return inst


def _dissonant_tone_cluster(root, dur):
    inst = _make_instrument(random.randint(0, 80))
    t = 0.0
    while t < dur:
        center = random.randint(40, 90)
        size = random.randint(3, 8)
        cd = random.uniform(0.1, 0.5)
        vel = random.randint(85, 127)
        for i in range(size):
            _add_notes(inst, [(center + i, t, min(t + cd, dur), vel)])
        t += cd + random.uniform(0.0, 0.15)
    return inst


def _dissonant_polytonal(root, scale, dur):
    """Play in a tritone-transposed key to clash with consonant tracks."""
    inst = _make_instrument(random.choice(GM_MELODIC))
    t, base = 0.0, (root + 6) + 60
    while t < dur:
        pitch = base + random.choice(scale)
        nd = random.uniform(0.15, 0.5)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(70, 110))])
        t += nd
    return inst


def _dissonant_bass_clash(root, dur):
    inst = _make_instrument(random.choice(GM_BASS))
    t, base = 0.0, root + 36
    while t < dur:
        pitch = base + random.choice([1, 6, 11])
        nd = random.uniform(0.2, 0.6)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(70, 110))])
        t += nd
    return inst


def _dissonant_chromatic_run(root, dur):
    inst = _make_instrument(random.choice(GM_MELODIC))
    t, pitch = 0.0, random.randint(48, 72)
    direction = random.choice([1, -1])
    while t < dur:
        nd = random.uniform(0.05, 0.15)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(80, 120))])
        pitch += direction
        if pitch > 96 or pitch < 36:
            direction *= -1
        t += nd
    return inst


def _dissonant_pad_clash(root, scale, dur):
    inst = _make_instrument(random.choice(GM_PAD))
    t, base = 0.0, (root + random.choice([1, 5, 6])) + 48
    while t < dur:
        chord = random.choice(DISSONANT_CHORD_TYPES)
        cd = random.uniform(1.0, 2.5)
        vel = random.randint(50, 80)
        for iv in chord:
            _add_notes(inst, [(base + iv, t, min(t + cd, dur), vel)])
        t += cd
    return inst


def _dissonant_bitonality(root, scale, dur):
    inst = _make_instrument(random.choice(GM_STRINGS))
    t = 0.0
    other_scale = MINOR_SCALE if scale == MAJOR_SCALE else MAJOR_SCALE
    base = (root + random.choice([3, 5, 8])) + 55
    while t < dur:
        pitch = base + random.choice(other_scale)
        nd = random.uniform(0.2, 0.5)
        _add_notes(inst, [(pitch, t, min(t + nd, dur), random.randint(60, 100))])
        t += nd + random.uniform(0.0, 0.1)
    return inst


DISSONANT_GENERATORS_PURE = [
    _dissonant_random_melody, _dissonant_cluster_chords, _dissonant_tone_cluster,
    _dissonant_bass_clash, _dissonant_chromatic_run,
]

DISSONANT_GENERATORS_KEYED = [
    _dissonant_polytonal, _dissonant_pad_clash, _dissonant_bitonality,
]


# ===== Top-level =====

def generate_consonant_midi(path: str):
    midi = pretty_midi.PrettyMIDI(initial_tempo=random.randint(80, 140))
    root = random.randint(0, 11)
    scale = random.choice([MAJOR_SCALE, MINOR_SCALE, PENTATONIC, BLUES_SCALE])
    duration = random.uniform(3.0, 5.0)

    num_tracks = random.randint(2, 8)
    gens = random.sample(CONSONANT_GENERATORS, min(num_tracks, len(CONSONANT_GENERATORS)))
    if num_tracks > len(CONSONANT_GENERATORS):
        gens += random.choices(CONSONANT_GENERATORS, k=num_tracks - len(CONSONANT_GENERATORS))

    for gen in gens:
        midi.instruments.append(gen(root, scale, duration))
    midi.write(path)


def generate_dissonant_midi(path: str):
    midi = pretty_midi.PrettyMIDI(initial_tempo=random.randint(60, 180))
    root = random.randint(0, 11)
    scale = random.choice([MAJOR_SCALE, MINOR_SCALE])
    duration = random.uniform(3.0, 5.0)

    num_tracks = random.randint(2, 8)
    strategy = random.choice(["all_dissonant", "polytonal", "mixed"])

    if strategy == "all_dissonant":
        for _ in range(num_tracks):
            gen = random.choice(DISSONANT_GENERATORS_PURE)
            midi.instruments.append(gen(root, duration))

    elif strategy == "polytonal":
        num_good = random.randint(1, max(1, num_tracks // 2))
        num_bad = num_tracks - num_good
        good_gens = random.sample(CONSONANT_GENERATORS, min(num_good, len(CONSONANT_GENERATORS)))
        for gen in good_gens:
            midi.instruments.append(gen(root, scale, duration))
        for _ in range(num_bad):
            gen = random.choice(DISSONANT_GENERATORS_KEYED)
            midi.instruments.append(gen(root, scale, duration))

    else:
        good_gens = random.sample(CONSONANT_GENERATORS, min(2, len(CONSONANT_GENERATORS)))
        for gen in good_gens:
            midi.instruments.append(gen(root, scale, duration))
        for _ in range(num_tracks - 2):
            gen = random.choice(DISSONANT_GENERATORS_PURE)
            midi.instruments.append(gen(root, duration))

    midi.write(path)


def generate_dataset(num_per_class: int = 500):
    consonant_dir = os.path.join(DATA_SYNTHETIC, "consonant")
    dissonant_dir = os.path.join(DATA_SYNTHETIC, "dissonant")
    os.makedirs(consonant_dir, exist_ok=True)
    os.makedirs(dissonant_dir, exist_ok=True)

    print(f"Generating {num_per_class} consonant multi-track samples (2-8 tracks)...")
    for i in range(num_per_class):
        generate_consonant_midi(os.path.join(consonant_dir, f"consonant_{i:04d}.mid"))

    print(f"Generating {num_per_class} dissonant multi-track samples (2-8 tracks)...")
    for i in range(num_per_class):
        generate_dissonant_midi(os.path.join(dissonant_dir, f"dissonant_{i:04d}.mid"))

    print(f"Dataset generated: {num_per_class * 2} total files in {DATA_SYNTHETIC}")


if __name__ == "__main__":
    generate_dataset()
