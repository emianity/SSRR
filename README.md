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
ssrr_markers.py     mark the repeats and static blocks it finds as MIDI markers, in copies of MIDI files
tests/test_ssrr.py  sanity checks on synthetic pieces
```

## Installation

```bash
pip install ssrr-midi               # numpy, pandas, torch, pretty_midi, mido, matplotlib
```

This installs the module `ssrr` and four commands: `ssrr` (the same as `python ssrr.py` below), `ssrr-reference`,
`ssrr-plot` and `ssrr-markers`. From a clone of this repository, use `pip install .` instead, or `pip install -e ".[test]"` to work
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

`phrase_return` is the measure of material coming back after other music, as a theme or a section returns. In 90
Aria-MIDI validation performances (the first 300 s of each), 17.2% of the frames lie on a long repeat: 11.6% return
and 5.5% restate (played again straight away, or a figure repeated back to back).

## Measures

Every measure is computed for two path lengths: `phrase` (8 s) and `motif` (4 s). Apart from `loop`, every measure is
a share of the scored frames. Frames are 0.25 s long, and a frame is scored if an onset lies within reach of the
smoothing window.

| Column | Meaning |
|---|---|
| `phrase_cover` | **Repetition rate.** Share of the frames that repeat earlier material. |
| `phrase_far` | Share of the frames that repeat material at least 20 s back. |
| `phrase_long` | Share of the frames on a long repeat: a chain of consecutive repeating frames lasting at least 8 s, whose lag changes by at most 0.5 s from one frame to the next. Such a repeat is at least 8 s longer than its path. |
| `phrase_return` | Share of the frames on a long repeat that **returns**: at least `--gap` (8 s) of other music lies between the end of the earlier passage and the start of the repeat (A … A). A frame that also lies on a long repeat nearer than that restates instead: in A A A A, the last A lies 20 s past the first, but the music between them is A itself. |
| `phrase_restate` | Share of the frames on a long repeat that is not a return: a passage played again straight away (A A), or a figure repeated back to back. `phrase_long` = `phrase_return` + `phrase_restate`. |
| `phrase_prompt_return` | Share of the frames that return to material before `--start`, e.g. a prompt's. Always 0 without `--start`. A line's ends are fuzzy by a second or two, so a return of material just after `--start` can count its first few frames. |
| `phrase_loop` | Share of the **repeating** frames that are in back-to-back periodic repetition: for some lag *P* at which frame *i* repeats, frame *i − P* also repeats, at a lag within 0.5 s of *P*. |
| `phrase_static` | Share of the frames inside a static block: material that resembles some earlier frame in any order (see below). |
| `motif_*` | The same measures with 4 s paths. |
| `orig_*` | The same, but matches inside static blocks also count as repeats. `static` is the same in both versions. |
| `seconds` | Duration scored: last onset + 1 s (or `--crop`). |
| `notes`, `frames` | Number of notes, and number of frames scored. |
| `silent_share` | Share of the duration spent in gaps of more than 5 s between onsets. This flags samples made mostly of silence: their silent frames are not scored. |
| `gap` | CSV only: the `--gap` the row was scored with. |
| `thresholds` | CSV only: the thresholds the row was scored with, as JSON in the format of `calibrate --out`. |

The main measures (no prefix) exclude matches inside static blocks. Without the exclusion, a sample stuck in one short
figure would count almost every frame as repeating, as `far` and `long`, and as looping.

The first 8 s (4 s for `motif`) of a piece cannot repeat anything earlier, but they are still scored. Even a piece
that repeats as much as possible therefore has `cover` < 1.

`return`, `restate` and `prompt_return` are new in 0.3.0; every other measure is unchanged from 0.2.0. A scores CSV
written by 0.2 has other columns, so 0.3 does not add to it: score into a new `--out`.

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

**Self-similarity.** For each transposition *k* ∈ {−6, …, 5} semitones, $S_k(i,j) = \mathbf{x}_i^\top
\mathbf{P}_k \mathbf{x}_j$ is the cosine similarity between frame *i* and frame *j* shifted by *k* semitones
(Müller & Clausen 2007; Goto 2006). Each matrix is averaged along paths of *L* frames centred on (*i*, *j*): at each
step, *i* moves one frame and *j* moves *s* frames (rounded). The slopes *s* ∈ {0.66, 0.8, 1, 1.25, 1.5} let two
occurrences differ in tempo by up to 1.5×, and the best one is kept:

$$D_k(i,j) = \max_s \frac{1}{L} \sum_{l=-L/2}^{L/2-1} S_k\big(i+l, j+\mathrm{round}(sl)\big)$$

$$A_k(i,j) = \max_s \frac{1}{L} \sum_{l=-L/2}^{L/2-1} S_k\big(i+l, j-\mathrm{round}(sl)\big)$$

$D$ follows the diagonal (both passages forward in time). $A$ follows the anti-diagonal (one passage reversed).
There are two path lengths: *L* = 32 frames (8 s, phrase) and *L* = 16 frames (4 s, motif).

**Repeats versus static blocks.** A repeat is ordered: it is similar along the diagonal only. A stretch of
unchanging material, such as one texture on one harmony or a passage confined to one register, resembles itself in
any order: it is similar in both directions. SSRR therefore uses two quantities:

- the line contrast $E(i,j) = \max_k \big(D_k(i,j) - A_k(i,j)\big)$;
- the static similarity $B(i,j) = \max_k \min\big(D_k(i,j), A_k(i,j)\big)$.

Frame *i* **repeats earlier material** at lag *i − j* when all three conditions hold:

- the two paths do not overlap (*j* ≤ *i − L*);
- $E(i,j) > \tau$;
- the pair is not inside a static block, that is, $B(i,j) \le \tau_s$ at both path lengths.

Every lag at which a frame repeats is kept. A passage heard a third time can therefore match both earlier
occurrences, and a short repeat does not hide a longer one that overlaps it.

**Returns versus restatements.** A long repeat is a line of *n* frames at lag *P*. A path that half overlaps a repeat
already matches, so the line spans about the repeated passage itself, and *P − n* frames of other music lie between
the end of the earlier passage and the start of the repeat. On synthetic pieces A–B–A with exact copies of A (12–40
s) and B lasting 0–20 s, *P − n* came out 1–2 s short of B's length. Under a tempo difference the lag drifts along
the line, and the gap is read with the lag at each frame. A frame **returns** when every long line it lies on leaves
at least `--gap` seconds (default 8 s, one phrase path); if any leaves less, it **restates**.

The default sits in a sparse part of the distribution, not at a natural break. In the 90 Aria validation
performances (first 300 s each), the most distant long line of each frame on a long repeat leaves:

| Music between | < 0 s (overlapping) | 0–2 s | 2–14 s | 14–20 s | 20–30 s | ≥ 30 s |
|---|---|---|---|---|---|---|
| Share of the long frames | 11.7% | 1.8% | 17.9% | 3.4% | 10.9% | 54.2% |

The 2–14 s band holds passages repeated after a short link or episode, where either name fits; 14–20 s is the
sparsest. The share of frames that return moves little with the gap: 12.5% at 6 s, 11.6% at 8 s, 10.2% at 16 s.
Report the gap you used, and try another to check that a conclusion does not hang on it.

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

## Marking sections in MIDI files

`ssrr_markers.py` writes what the phrase path finds into copies of MIDI files, as MIDI marker events. DAWs such as
Reaper, Logic and Cubase show them on the timeline; MuseScore ignores them. In Logic, open the file (File > Open):
markers are global data, which an import into an existing project leaves out.

```bash
python ssrr_markers.py /data/maestro-v3.0.0 --out /data/maestro-v3.0.0-ssrr --procs 64 --long_procs 24
```

Every MIDI file under the input folder (searched recursively) is copied to the same relative path under `--out`. The
input is never changed: `--out` must neither lie inside it nor contain it. The input's top-level non-MIDI files,
except a `sections.csv`, are copied too (for MAESTRO: the CSV, JSON, LICENSE and README), so the output can be used
as the dataset itself.

With the package installed, the same command is `ssrr-markers`.

**What each copy gets.** The first track receives:

- a text event at 0 s with the piece's phrase scores, e.g.
  `SSRR phrase: repetition 39.3% (40.8% with static blocks), long 0.0% (31.0%), return 0.0% (20.3%), static 16.9%`.
  The first numbers are `phrase_cover`, `phrase_long` and `phrase_return`, as `ssrr.py score` reports them; the
  numbers in brackets are the same measures with static blocks included (`orig_phrase_cover`, `orig_phrase_long`,
  `orig_phrase_return`), which the sections follow;
- a marker at the start of every section. The sections follow one another without gaps and cover the whole piece.
  Every marker starts with `SSRR `, which tells it apart from the file's own markers.

| Marker | Section |
|---|---|
| `SSRR Return of 0:00-0:18` | A long repeat, as `orig_phrase_long` counts it (a chain of at least 8 s of frames that repeat earlier material, whose lag moves by at most 0.5 s from one frame to the next), that comes back after other music: most of its frames return, as `orig_phrase_return` counts them. The marker names the earlier passage (m:ss–m:ss). When the passage repeats several earlier occurrences, up to three are named and `(+N more)` counts the rest. |
| `SSRR Restatement of 0:05-0:20` | A long repeat most of whose frames restate: the passage played again straight away, or a figure repeated back to back, with less than `--gap` (8 s) of other music since the earlier passage. |
| `SSRR Return of 0:03-0:15 (-3)` | A transposed repeat: here the passage of 0:03–0:15 comes back 3 semitones lower. `(+3)` would be 3 semitones higher. |
| `SSRR Static` | At least 8 s inside a static block that is not part of a repeat. |
| `SSRR Other` | Everything else: new material, and repeats too short or too unsteady to count as long. |

Rules for drawing the sections:

- Matches inside static blocks count. `phrase_cover` and `phrase_long` leave them out, so that a figure looping in
  place does not count as repetition. But a passage made of such figures (an arpeggio held over each chord, say)
  that comes back later is still a repeat, and is marked as one. For example, a performance of Chopin's Étude
  Op. 10 No. 8 (`2014/MIDI-UNPROCESSED_16-18_R1_2014_MID--AUDIO_18_R1_2014_wav--3.midi`) has `phrase_long` 0.0%
  but `orig_phrase_long` 31.0%. It gets a Restatement at 0:26 (of 0:05–0:20, 6 s after it ends), a Return at 0:46
  (of 0:03–0:15, 3 semitones lower) and a Return of the opening at 1:33.
- A section is a Return when most of its frames return by the rule of `phrase_return` (a frame also on a long
  repeat nearer than `--gap` restates), and a Restatement otherwise. A Return section can therefore name an earlier
  passage that it also restates, and the reverse: each earlier passage carries its own gap in `sections.csv`.
- A repeat's transposition is the one (from −6 to +5 semitones) of its best match at each frame. Where it changes
  for at least 8 s, the repeat is cut into two sections; a shorter change does not cut it.
- Pieces of one repeat less than 8 s apart, at the same transposition and at lags within 2 s of each other, are
  joined: a repeat broken by a short dropout stays one.
- A new Return or Restatement section starts wherever another repeat begins. Starts within 4 s of each other count as one. Each
  earlier passage therefore lies before the marker that names it.
- Where a repeat and a static block overlap, the repeat wins.
- An earlier passage shorter than 2 s is not named when a longer one is. This is the end of a repeat that stops
  just after the section starts.
- An Other stretch shorter than 2 s joins the section before it, so static blocks less than 2 s apart become one
  Static section.

No other event is changed. Each copy is checked to have the same notes as its original, and no marker goes past the
file's last event, so the length is unchanged too. A file that already carries SSRR markers (from a marked copy used
as input) gets them replaced, not doubled. The file's own markers are always kept.

The sections show the repetition SSRR finds; they are not a formal analysis. They carry no A/B labels, and repeats
shorter than 8 s are not marked.

**`sections.csv`.** `--out` also gets `sections.csv`, with one row per file:

| Column | Content |
|---|---|
| `midi_filename` | Path relative to the input folder, as in MAESTRO's CSV. |
| `seconds`, `phrase_cover`, `phrase_long`, `phrase_return`, `phrase_static`, `orig_phrase_cover`, `orig_phrase_long`, `orig_phrase_return`, `gap`, `thresholds` | As in `ssrr.py score`. |
| `repeats`, `returns`, `restatements`, `statics` | Number of repeat sections (Return and Restatement together), of each kind, and of Static sections. |
| `sections` | JSON list of `{"start", "end", "kind", "earlier": [[start, end, transposition, gap], ...]}`, in seconds and semitones. `earlier` lists every earlier passage, not only the three a marker names; `gap` is the music between the end of that earlier passage and the start of the repeat along its line (*P − n*; negative where the two overlap, as in a figure repeated back to back). Earlier passages that share more than half their length are listed as one, with the smallest of their gaps: a frame on a repeat nearer than `--gap` restates. |
| `rules` | The version of the marking rules (currently `3`: rules 2 marked every long repeat `Repeat of`). |

`sections.csv` describes the files as they are marked now. A rerun under the same thresholds, gap and rules skips
the files it lists (if they are still there), so an interrupted run resumes. Each file holds the markers of one run,
so a run under other `--thresholds` or another `--gap`, or by a version of `ssrr_markers.py` with other rules, marks
every file again. To mark every file again under the same settings, delete `sections.csv`.

**Long files.** Memory grows with the square of the duration. The longest MAESTRO performance (44 minutes) needs
about 7 minutes and 7.1 GB on one thread. Files longer than `--long_seconds` (1200 s) therefore run first, with
`--long_procs` workers. Their durations come from `maestro-v3.0.0.csv` when the input folder has one; otherwise
every file runs with `--procs`.

### Result on MAESTRO v3.0.0

These figures come from the first version of the rules (`rules` 1): static blocks were left out, transpositions
were not marked, and every long repeat was a Repeat section. Under the current rules, more passages are marked as
repeats (and fewer as Static or Other), each as a Return or a Restatement; the Bach example below shows the change.

All 1276 performances (198 hours) were marked in 20 to 45 minutes with the command above, depending on the load of
the shared 96-core server:

| Section | Count | Median length | Share of the time |
|---|---|---|---|
| Repeat | 7963 | 12.5 s | 17.9% |
| Static | 2639 | 21.0 s | 9.9% |
| Other | 8891 | 33.3 s | 72.2% |

- **Repeats per performance:** median 4, maximum 54; 179 performances have none.
- **Earlier passages:** 69% of Repeat sections (5472) name one, and the rest name two or more.
- **Mean `phrase_cover`:** 39.3% (SD 14.9), in line with the 112 whole performances above (40.7%).

Repeat sections take up about as much time as `phrase_long` (mean 16.3%), not `phrase_cover`; a little more,
because pieces of one repeat are joined across short dropouts. The remaining repeating frames belong to repeats
shorter than 8 s, which stay in Other.

For example, `2014/MIDI-UNPROCESSED_16-18_R1_2014_MID--AUDIO_16_R1_2014_wav--1.midi` is Bach's Prelude and Fugue in
C major, BWV 846 (239 s). Under rules 1 it got the text `SSRR phrase: repetition 33.5%, long 18.1%, static 9.4%`
and three markers:

```
0:00  SSRR Other
1:22  SSRR Repeat of 0:19-1:02
2:03  SSRR Other
```

Under rules 3 the repeat at 1:22 is a Return found 5 semitones up, and a second one appears at 3:22:

```
0:00  SSRR Other
1:22  SSRR Return of 0:19-1:02 (+5)
2:04  SSRR Other
3:22  SSRR Return of 2:37-2:46
3:32  SSRR Other
```

## Python API

```python
import ssrr

notes = ssrr.midi_notes("piece.mid")         # [(onset_seconds, pitch, velocity), ...], drums excluded
s = ssrr.score_notes(notes)                  # dict: seconds, notes, frames, silent_share, phrase_cover, ...
print(f"repetition rate {s['phrase_cover']:.1%}, return {s['phrase_return']:.1%}")

ssrr.score_file("piece.mid", crop=120.0)     # first 120 s only, as the real reference excerpts are cut
ssrr.score_notes(notes, start=30.0)          # score frames from 30 s on (e.g. a continuation after a prompt),
                                             # matched against everything before them
ssrr.score_notes(notes, paths=ssrr.load_thresholds("thresholds.json"))
ssrr.score_notes(notes, gap=16.0)            # count as returns only repeats after at least 16 s of other music
```

Notes from any source, such as decoded model tokens, can be passed directly as `(onset seconds, pitch, velocity)`
tuples, without writing MIDI.

## Command-line options

`python ssrr.py score INPUT [INPUT ...]`

| Option | Default | |
|---|---|---|
| `--out` | temporary file | Per-file CSV. Rows already in it under the same `--start`, `--crop`, `--thresholds` and `--gap` are kept and not rescored, so an interrupted run resumes. |
| `--procs` | half the CPUs | Worker processes, each single-threaded. |
| `--start` | 0 | Score only the frames from this time (s) on. |
| `--crop` | off | Score only the first *N* seconds of every file. |
| `--thresholds` | built-in | JSON from `calibrate --out`. |
| `--gap` | 8 | Seconds of other music between a long repeat and its earlier passage for it to return rather than restate. |

`python ssrr.py calibrate`: `--metadata` (required), `--split` (default `validation`, or `all`), `--pairs 60`,
`--max_seconds 300`, `--fpr 0.02`, `--max_files` (a random subset, for a quick check), `--threads`, `--out`.

`python ssrr_reference.py SCORES.csv --reference REF --out DIR`: `--bin 0.05`, `--real_pieces 200`,
`--min_real 20`, `--min_seconds 270`, `--seed 0`, `--procs`, `--thresholds`, `--gap 8` (the scores' gap: only rows
scored under it are used, and the real excerpts are scored with it).

`python ssrr_plot.py FILE [FILE ...]`: `--labels`, `--path phrase|motif`, `--thresholds`, `--out` (writes `.png`
and `.pdf`).

`python ssrr_markers.py INPUT --out DIR`: `--procs` (half the CPUs), `--long_procs` (default: `--procs`),
`--long_seconds 1200`, `--thresholds`, `--gap 8`.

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
- a long repeat is a return after other music (A B A) and a restatement straight away (A A) or in a loop (A A A A),
  `--gap` moves the line between the two, and `prompt_return` counts only returns to material before `--start`;
- `--start` and `--crop` behave as documented;
- the CLI resumes from its CSV, and scores again under other thresholds or another `--gap`;
- `ssrr_markers.py`:
  - marks a repeat where it starts and names the passage it repeats, also when the repeat's band of lags merges and
    splits, as a Return after other music and a Restatement straight away;
  - names a transposed repeat with its transposition, and cuts a repeat where the transposition changes;
  - marks a repeat made of static blocks, which `phrase_long` leaves out;
  - leaves the notes, the input and the file's own markers unchanged, also when `--out` contains the input or links
    into it;
  - places markers by the tempo that plays when several tempo changes share a tick;
  - marks files again when they are missing or were marked under other thresholds, rules or `--gap`.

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
