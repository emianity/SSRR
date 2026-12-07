# SSRR: Self-Similarity Repetition Rate for performance MIDI

SSRR measures how much of a piece of **performance MIDI** repeats material heard earlier in the same piece. It was
built to evaluate long-form symbolic music generation: does a generated piece bring back earlier phrases the way
real music does?

Exact note matching finds little repetition in performance MIDI. A repeated passage differs in expressive timing,
velocity, chord spreading, ornamentation and tempo, may be transposed, and is not aligned to bar lines. SSRR adapts
self-similarity methods from audio-based music structure analysis to note onsets. It tolerates:

- timing and velocity variation, and differently spread chords (onsets are smoothed over 0.5 s);
- tempo differences of up to 1.5× between two occurrences;
- transposition (all 12 pitch-class shifts);
- a missing, added or altered note.

It also separates a **repeat** (an earlier passage that comes back in order) from a **static block** (one texture or
harmony that goes on unchanged), which otherwise looks like repetition.

```
ssrr.py             the measure, plus the CLI: score MIDI files, calibrate thresholds
ssrr_reference.py   compare scores with real performances of the same duration (e.g. MAESTRO)
ssrr_plot.py        draw the self-similarity matrix with the repeats and static blocks it finds
tests/test_ssrr.py  sanity checks on synthetic pieces
```

## Installation

```bash
pip install ssrr-midi               # numpy, pandas, torch, pretty_midi, matplotlib
```

This installs the module `ssrr` and three commands: `ssrr` (the same as `python ssrr.py` below), `ssrr-reference`
and `ssrr-plot`. From a clone of this repository, use `pip install .` instead, or `pip install -e ".[test]"` to work
on the code and run the tests. The scripts also run without installing: `pip install -r requirements.txt`, then
`python ssrr.py ...`.

SSRR runs on the CPU, and a CPU-only PyTorch build is enough. On Linux, plain `pip install torch` downloads the much
larger CUDA build, so install the CPU build first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. Tested with Python 3.11, numpy 2.3,
pandas 2.3, PyTorch 2.8, pretty_midi 0.2.11 and matplotlib 3.10.

## Quick start

```bash
# 1. Score MIDI files. Give files or folders (searched recursively for .mid/.midi);
#    name=folder labels a group. Prints a per-group summary; per-file scores go to --out.
python ssrr.py score model_a=samples/model_a model_b=samples/model_b --out scores.csv --procs 16

# 2. Compare every sample with real performances of the same duration (here: MAESTRO v3.0.0).
python ssrr_reference.py scores.csv --reference /data/maestro-v3.0.0 --out reference/ --procs 16

# 3. Look at what the measure sees in individual pieces.
python ssrr_plot.py samples/model_a/0.mid samples/model_b/0.mid --labels "model A" "model B" --out ssm
```

`phrase_cover` is the repetition rate. For orientation, 112 whole MAESTRO v3.0.0 performances (median 355 s) have a
mean `phrase_cover` of 40.7% (SD 14.8). The opening 2.6–3.1 minutes of MAESTRO performances average about 28%,
because a longer excerpt holds more repetition. **Compare samples with real music of the same duration**
(`ssrr_reference.py`), not with each other's raw values alone.

## Measures

Every measure is computed for two path lengths: `phrase` (8 s) and `motif` (4 s). Apart from `loop`, every measure is
a share of the scored frames. Frames are 0.25 s long, and a frame is scored if an onset lies within reach of the
smoothing window.

| Column | Meaning |
|---|---|
| `phrase_cover` | **Repetition rate.** Share of the frames that repeat earlier material. |
| `phrase_far` | Share of the frames that repeat material at least 20 s back. |
| `phrase_long` | Share of the frames on a long repeat: a chain of consecutive repeating frames lasting at least 8 s, whose lag changes by at most 0.5 s from one frame to the next. Such a repeat is at least 8 s longer than its path. |
| `phrase_loop` | Share of the **repeating** frames that are in back-to-back periodic repetition: for some lag *P* at which frame *i* repeats, frame *i − P* also repeats, at a lag within 0.5 s of *P*. |
| `phrase_static` | Share of the frames inside a static block: material that resembles some earlier frame in any order (see below). |
| `motif_*` | The same measures with 4 s paths. |
| `orig_*` | The same, but matches inside static blocks also count as repeats. `static` is the same in both versions. |
| `seconds` | Duration scored: last onset + 1 s (or `--crop`). |
| `notes`, `frames` | Number of notes, and number of frames scored. |
| `silent_share` | Share of the duration spent in gaps of more than 5 s between onsets. This flags samples made mostly of silence: their silent frames are not scored. |
| `thresholds` | CSV only: the thresholds the row was scored with, as JSON in the format of `calibrate --out`. |

The main measures (no prefix) exclude matches inside static blocks. Without the exclusion, a sample stuck in one short
figure would count almost every frame as repeating, as `far` and `long`, and as looping.

The first 8 s (4 s for `motif`) of a piece cannot repeat anything earlier, but they are still scored. Even a piece
that repeats as much as possible therefore has `cover` < 1.

## How it works

The measure follows the self-similarity analysis of audio structure
(Foote 1999; Müller & Kurth 2006; Paulus et al. 2010; Müller 2021), applied to note onsets. The line contrast
that separates repeats from static blocks, and the calibration of the thresholds, are SSRR's own construction.

**Features.** Only each note's onset time, pitch and velocity are used: note offsets and the sustain pedal are
ignored, and all non-drum instruments are merged. On a 50 ms grid, every onset adds *v*/127 to the entry of its pitch
in a 128-dimensional vector (*v* = velocity). The grid is smoothed in time with a 0.5 s Hann window, then sampled
every Δ = 0.25 s. This gives frames **x**₁ … **x**ₙ, each scaled to unit length.

A frame with no onset within reach of the window is left out of all measures, so silence never counts as
repetition. The features keep the octave. Pitch-class (chroma) features, common in audio, matched unrelated tonal
pieces too readily.

**Self-similarity.** For each transposition *k* ∈ {−6, …, 5} semitones, $S^{(k)}_{ij} = \mathbf{x}_i^\top
\mathbf{P}_k \mathbf{x}_j$ is the cosine similarity between frame *i* and frame *j* shifted by *k* semitones
(Müller & Clausen 2007; Goto 2006). Each matrix is averaged along paths of *L* frames centred on (*i*, *j*). The slopes
*s* ∈ {0.66, 0.8, 1, 1.25, 1.5} let two occurrences differ in tempo by up to 1.5×:

$$D^{(k)}_{ij} = \max_s \frac{1}{L} \sum_{l=-L/2}^{L/2-1} S^{(k)}_{i+l,\; j+\mathrm{round}(sl)}, \qquad
A^{(k)}_{ij} = \max_s \frac{1}{L} \sum_{l=-L/2}^{L/2-1} S^{(k)}_{i+l,\; j-\mathrm{round}(sl)}.$$

$D$ follows the diagonal (both passages forward in time). $A$ follows the anti-diagonal (one passage reversed).
There are two path lengths: *L* = 32 frames (8 s, phrase) and *L* = 16 frames (4 s, motif).

**Repeats versus static blocks.** A repeat is ordered: it is similar along the diagonal only. A stretch of
unchanging material, such as one texture on one harmony or a passage confined to one register, resembles itself in
any order: it is similar in both directions. SSRR therefore uses two quantities:

- the line contrast $E_{ij} = \max_k (D^{(k)}_{ij} - A^{(k)}_{ij})$;
- the static similarity $B_{ij} = \max_k \min(D^{(k)}_{ij}, A^{(k)}_{ij})$.

Frame *i* **repeats earlier material** at lag *i − j* when all three conditions hold:

- the two paths do not overlap (*j* ≤ *i − L*);
- $E_{ij} > \tau$;
- the pair is not inside a static block, that is, $B_{ij} \le \tau_s$ at both path lengths.

Every lag at which a frame repeats is kept. A passage heard a third time can therefore match both earlier
occurrences, and a short repeat does not hide a longer one that overlaps it.

## Thresholds and calibration

| Path | Frames | τ (line) | τ_s (static) | Recall of exact repeats |
|---|---|---|---|---|
| phrase (8 s) | 32 | 0.195 | 0.312 | 93.7% |
| motif (4 s) | 16 | 0.298 | 0.402 | 86.5% |

The built-in thresholds were calibrated on data independent of MAESTRO: 60 pairs of 300 s validation performances
of different works from Aria-MIDI (Bradshaw & Colton 2025). Each frame of one performance was scored against the
other performance, placed before it. Each threshold was set so that 2% of these frames exceed it: a 2% false-positive
rate on unrelated music.

Recall was measured on exact repeats: frames inside a passage of eight chords (one of which may differ) that already
occurred at least one path length earlier.

To calibrate on your own data:

```bash
python ssrr.py calibrate --metadata /data/maestro-v3.0.0/maestro-v3.0.0.csv --split validation \
    --pairs 60 --max_seconds 300 --fpr 0.02 --out thresholds.json
python ssrr.py score samples/ --thresholds thresholds.json --out scores.csv   # also ssrr_reference.py / ssrr_plot.py
```

`--metadata` is a MAESTRO-style CSV with these columns:

- `midi_filename`, relative to the CSV's folder;
- `split`;
- `canonical_composer` and `canonical_title`. Performances with the same composer and title count as the same work,
  and pairs are always drawn from different works.

Any dataset can be described this way. The original calibration read a tokenized copy of Aria-MIDI, with onsets
quantized to 10 ms and velocities to bins of 4. Recalibrating on MIDI files can therefore give slightly different values.
Numbers are comparable only under the same thresholds.

## Comparing with real music of the same duration

A longer excerpt contains more repetition. `ssrr_reference.py` therefore compares each sample with real performances
of the same duration, in the spirit of the structureness indicator of Wu & Yang (2020): it judges generated values
against real music rather than treating more repetition as better.

1. Each sample's duration (last onset + 1 s) is assigned to a bin $60 \cdot 1.05^m$ s on a log scale. A sample is
   then within 2.5% of its bin centre (`--bin`; `--bin 0` matches each sample's exact duration, which is slower).
2. The reference performances of at least 270 s (`--min_seconds`) are put once in a fixed random order (`--seed 0`).
   For each bin, the first 200 (`--real_pieces`) of them whose MIDI lasts at least the bin duration are cut at their
   start to that duration and scored the same way. They are cut by keeping onsets before *duration* − 1 s and
   scoring over *duration* seconds, so a cut excerpt and a whole sample of the same length are measured alike.
3. A bin with fewer than 20 such performances (`--min_real`) gives no reference. Its samples are counted under
   `No real`.

`--reference` takes one of:

- a MAESTRO root that holds `maestro-v3.0.0.csv`;
- a MAESTRO-style CSV, whose `duration` column, if present, is used for the length filter;
- any folder of MIDI files, filtered by MIDI length.

The script writes these files to `--out`:

| File | Content |
|---|---|
| `per_sample.csv` | The scores, plus for each measure `<measure>_real` (mean over the bin's real excerpts) and `<measure>_pct` (percentile of the sample among them, in %), `bin` and `n_real`. |
| `summary.csv`, `summary.md` | Per group: mean ± SD (ddof = 1) over samples, the real mean, the number of samples above their real mean, and the median percentile. |
| `real.csv`, `reference_pieces.csv` | Caches of the real excerpts' scores and the reference MIDI lengths. A rerun, or a later run with more samples, scores only what is missing. Rows record their reference folder and thresholds, so a run with another `--reference` or other `--thresholds` scores its own excerpts. |

To score whole reference pieces instead, run `ssrr.py score` on their folder.

## Python API

```python
import ssrr

notes = ssrr.midi_notes("piece.mid")         # [(onset_seconds, pitch, velocity), ...], drums excluded
s = ssrr.score_notes(notes)                  # dict: seconds, notes, frames, silent_share, phrase_cover, ...
print(f"repetition rate {s['phrase_cover']:.1%}")

ssrr.score_file("piece.mid", crop=120.0)     # first 120 s only, as the real reference excerpts are cut
ssrr.score_notes(notes, start=30.0)          # score frames from 30 s on (e.g. a continuation after a prompt),
                                             # matched against everything before them
ssrr.score_notes(notes, paths=ssrr.load_thresholds("thresholds.json"))
```

Notes from any source, such as decoded model tokens, can be passed directly as `(onset seconds, pitch, velocity)`
tuples, without writing MIDI.

## Command-line options

`python ssrr.py score INPUT [INPUT ...]`

| Option | Default | |
|---|---|---|
| `--out` | temporary file | Per-file CSV. Rows already in it under the same `--start`, `--crop` and `--thresholds` are kept and not rescored, so an interrupted run resumes. |
| `--procs` | half the CPUs | Worker processes, each single-threaded. |
| `--start` | 0 | Score only the frames from this time (s) on. |
| `--crop` | off | Score only the first *N* seconds of every file. |
| `--thresholds` | built-in | JSON from `calibrate --out`. |

`python ssrr.py calibrate`: `--metadata` (required), `--split` (default `validation`, or `all`), `--pairs 60`,
`--max_seconds 300`, `--fpr 0.02`, `--max_files` (a random subset, for a quick check), `--threads`, `--out`.

`python ssrr_reference.py SCORES.csv --reference REF --out DIR`: `--bin 0.05`, `--real_pieces 200`,
`--min_real 20`, `--min_seconds 270`, `--seed 0`, `--procs`, `--thresholds`.

`python ssrr_plot.py FILE [FILE ...]`: `--labels`, `--path phrase|motif`, `--thresholds`, `--out` (writes `.png`
and `.pdf`).

## Runtime and memory

Measured on one CPU thread:

| Piece | Time | Peak memory |
|---|---|---|
| 5-minute piece | about 4 s | 0.5 GB |
| 16-minute piece | about 55 s | 1.3 GB |

Both grow roughly with the square of the duration, because the matrices are *T* × *T*. When you raise `--procs`,
allow that much memory per worker for your longest pieces.

## Scope and limitations

- SSRR is designed and calibrated for solo piano performance MIDI. Other instruments are merged into one pitch
  vector, and drums are ignored.
- Only onsets are used. Two passages that differ only in note lengths or pedalling count as the same.
- The measure detects repetition; it does not judge it. More repetition is not better. Compare with real music of
  the same duration.
- Thresholds are fixed per path length. Recalibrate if your material differs much from piano music, and report the
  thresholds you used.

## Tests

```bash
python tests/test_ssrr.py        # or: python -m pytest tests
cd /tmp && SSRR_TEST_INSTALLED=1 python -m pytest /path/to/SSRR/tests    # test the installed package instead
```

The tests build synthetic pieces and check that:

- unrelated material scores 0;
- an exact repeat, and a transposed, slower and varied repeat, cover the second half;
- a held texture is static, not repetition;
- a looped ostinato counts as repetition only when static blocks are included;
- `--start` and `--crop` behave as documented;
- the CLI resumes from its CSV.

## References

- Bradshaw, L. & Colton, S. (2025). Aria-MIDI: A dataset of piano MIDI files for symbolic music modeling. *ICLR*.
- Foote, J. (1999). Visualizing music and audio using self-similarity. *ACM Multimedia*, 77–80.
- Goto, M. (2006). A chorus section detection method for musical audio signals and its application to a music
  listening station. *IEEE TASLP* 14(5), 1783–1794.
- Hawthorne, C. et al. (2019). Enabling factorized piano music modeling and generation with the MAESTRO dataset.
  *ICLR*.
- Müller, M. (2021). *Fundamentals of Music Processing* (2nd ed.). Springer.
- Müller, M. & Clausen, M. (2007). Transposition-invariant self-similarity matrices. *ISMIR*, 47–50.
- Müller, M. & Kurth, F. (2006). Enhancing similarity matrices for music audio analysis. *ICASSP*, 437–440.
- Paulus, J., Müller, M. & Klapuri, A. (2010). Audio-based music structure analysis. *ISMIR*, 625–636.
- Wu, S.-L. & Yang, Y.-H. (2020). The Jazz Transformer on the front line: Exploring the shortcomings of AI-composed
  music through quantitative measures. *ISMIR*, 142–149.

## License

SSRR is released under the [MIT License](https://github.com/emianity/SSRR/blob/main/LICENSE): you may use, modify and redistribute it for any purpose,
including commercial use, provided the copyright and license notice are kept.
