#!/usr/bin/env python3
"""SSRR: how much of a performance-MIDI piece repeats earlier material, from a soft self-similarity matrix.

A repeated passage in performance MIDI is rarely an exact copy: timing, velocity, chord spreading, ornaments and
tempo differ, and it may be transposed. This measure tolerates all of these:

  Features    every onset adds velocity / 127 to its pitch on a 50 ms grid, smoothed with a 0.5 s Hann window and
              sampled every 0.25 s; each frame is scaled to unit length. Frames with no onset in reach are not scored.
  Similarity  cosine similarity of every pair of frames under 12 transpositions (-6..+5 semitones), averaged along
              paths of 8 s (phrase) or 4 s (motif) at slopes 0.66-1.5 (tempo may differ by up to 1.5x).
  Order       line contrast = diagonal average minus anti-diagonal average. A repeat is a line (similar in order
              only); a stretch of unchanging material is a block (similar in any order) and is not a repeat.
  Repeat      frame i repeats earlier material if, for some j <= i - path, the line contrast exceeds tau and the pair
              is not inside a static block (at either path length).

Measures over the scored frames: cover (the repetition rate), far (a repeat >= 20 s back), long (in a repeat lasting
>= 8 s at a steady lag), split into return (at least --gap, 8 s, of other music between the earlier passage and the
repeat: A ... A) and restate (less: A A, or a figure repeated back to back), prompt_return (a return of material
before --start, e.g. a prompt's), loop (share of the repeating frames in back-to-back periodic repetition) and static
(inside a static block). See README.md.

Usage:
    python ssrr.py score samples/ [more_samples/ | name=dir/ | file.mid ...] [--out scores.csv] [--procs 8] [--gap 8]
    python ssrr.py calibrate --metadata maestro-v3.0.0.csv [--split validation] [--out thresholds.json]
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

HOP, GRID, SMOOTH = 0.25, 0.05, 0.5          # seconds: frame hop, onset grid, Hann smoothing window
SLOPES = [0.66, 0.8, 1.0, 1.25, 1.5]          # relative tempo of the two passages along a path
SHIFTS = range(-6, 6)                         # transpositions in semitones
FAR_S = 20.0                                  # a repeat at least this far back is "far"
LONG_S = 8.0                                  # a repeat this much longer than its path is "long"
RETURN_GAP_S = 8.0                            # a long repeat at least this far from the end of its earlier passage
                                              # "returns"; nearer, it "restates" (default of --gap)
SILENT_GAP = 5.0                              # silent_share: time in gaps longer than this between onsets
# path name: (path length in frames, line threshold tau, static threshold tau_static). Calibrated on Aria-MIDI
# validation (60 pairs of 300 s performances of different works, 2% false-positive rate); see ``calibrate``.
PATHS = {"phrase": (32, 0.195, 0.312), "motif": (16, 0.298, 0.402)}
STATS = ["cover", "far", "long", "return", "restate", "prompt_return", "loop", "static"]
MIDI_EXT = (".mid", ".midi")


# ----------------------------------------------------------------------------- notes and features

def midi_notes(path):
    """(onset seconds, pitch, velocity) of every note of a MIDI file, all non-drum instruments merged."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(path)
    return sorted((n.start, n.pitch, n.velocity) for inst in pm.instruments if not inst.is_drum for n in inst.notes)


def features(notes, t_end=None):
    """[T, 128] unit-length onset features every HOP seconds, and which frames hold anything."""
    t_end = t_end if t_end is not None else (max(n[0] for n in notes) + 1.0 if notes else 1.0)
    G = int(np.ceil(t_end / GRID)) + 1
    grid = np.zeros((G, 128), np.float32)
    for t, p, v in notes:
        g = int(t / GRID)
        if g < G:
            grid[g, p] += v / 127
    w = torch.from_numpy(np.hanning(int(round(SMOOTH / GRID)) + 1).astype(np.float32))
    sm = F.conv1d(torch.from_numpy(grid).T[:, None], w[None, None], padding=len(w) // 2)[:, 0, :G].T.numpy()
    X = sm[::int(round(HOP / GRID))]
    n = np.linalg.norm(X, axis=1, keepdims=True)
    live = n[:, 0] > 1e-6
    return np.where(live[:, None], X / np.maximum(n, 1e-6), 0).astype(np.float32), live


# ----------------------------------------------------------------------------- similarity

def enhance(S, L, direction=1):
    """Mean of S along centred paths of L frames at each slope, then the max over slopes. direction 1 follows
    the diagonal (both passages forward in time), -1 the anti-diagonal (one of them backward)."""
    T1, T2 = S.shape
    h = L // 2
    P = int(np.ceil(h * max(SLOPES))) + 1
    Sp = F.pad(S, (P, P, h, h))
    best = None
    for s in SLOPES:
        acc = torch.zeros_like(S)
        for k in range(-h, L - h):
            dk = direction * int(round(k * s))
            acc += Sp[h + k:h + k + T1, P + dk:P + dk + T2]
        acc /= L
        best = acc if best is None else torch.maximum(best, acc)
    return best


def transpose(Y, k):
    """Y with every frame shifted k semitones (pitches shifted off the 0..127 range are dropped)."""
    out = torch.zeros_like(Y)
    if k >= 0:
        out[:, k:] = Y[:, :Y.shape[1] - k]
    else:
        out[:, :k] = Y[:, -k:]
    return out


def enhanced_ssm(X, Y, L, shift=False):
    """Line contrast and static similarity of X's frames (rows) to Y's (columns), each the max over
    transpositions, and the raw untransposed similarity; with ``shift``, also the transposition each cell's line
    contrast comes from (int8, semitones that Y's frame is shifted by: +3 when X's passage is 3 semitones higher).

    line = enhanced along the diagonal minus enhanced along the anti-diagonal: high where one passage follows
    the other in order, near 0 inside a block, where a stretch of unchanging material looks like itself in
    any order. static = the smaller of the two: high only inside such a block."""
    X, Y = torch.from_numpy(X), torch.from_numpy(Y)
    line, static, raw, best = None, None, None, None
    for k in SHIFTS:
        S = X @ transpose(Y, k).T
        if k == 0:
            raw = S.clone()
        D, A = enhance(S, L, 1), enhance(S, L, -1)
        C = D - A
        if line is None:
            line = C
            best = torch.full(line.shape, k, dtype=torch.int8) if shift else None
        else:
            if shift:
                best[C > line] = k                      # the first transposition reaching the maximum
            line = torch.maximum(line, C)
        static = torch.minimum(D, A) if static is None else torch.maximum(static, torch.minimum(D, A))
    return (line, static, raw, best) if shift else (line, static, raw)


def near(a, b, tol):
    """Which entries of a lie within tol of some entry of the sorted array b."""
    if not len(b):
        return np.zeros(len(a), bool)
    k = np.searchsorted(b, a)
    lo = np.abs(a - b[np.clip(k - 1, 0, len(b) - 1)])
    hi = np.abs(a - b[np.clip(k, 0, len(b) - 1)])
    return np.minimum(lo, hi) <= tol


def chain(cur, prev, prev_len, tol=2):
    """For each lag in cur, the longest chain length among the lags of prev within tol of it (0 if none).
    Lags are distinct integers in sorted arrays, so a window of 2 tol + 1 values covers them all."""
    best = np.zeros(len(cur), int)
    for d in range(-tol, tol + 1):
        k = np.searchsorted(prev, cur + d)
        ok = k < len(prev)
        hit = np.zeros(len(cur), bool)
        hit[ok] = prev[k[ok]] == cur[ok] + d
        best[hit] = np.maximum(best[hit], prev_len[k[hit]])
    return best


def line_chains(R):
    """For a T x T bool repeat matrix (numpy: frame i repeats frame j): which frames repeat, the lags at which each
    does (sorted), and per lag the frames in the longest chain ending (fwd) and starting (bwd) there, each step to a
    lag within 2 frames (0.5 s) of the one before. The line through (frame, lag) is fwd + bwd - 1 frames long. Every
    (frame, lag) starts or continues its own line, so a short repeat never hides a long one overlapping it."""
    T = len(R)
    rep = R.any(1)
    lags = [np.sort(f - np.nonzero(R[f])[0]) if rep[f] else None for f in range(T)]
    fwd = [np.ones(len(x), int) if x is not None else None for x in lags]
    bwd = [np.ones(len(x), int) if x is not None else None for x in lags]
    for f in range(1, T):
        if rep[f] and rep[f - 1]:
            fwd[f] = 1 + chain(lags[f], lags[f - 1], fwd[f - 1])
    for f in range(T - 2, -1, -1):
        if rep[f] and rep[f + 1]:
            bwd[f] = 1 + chain(lags[f], lags[f + 1], bwd[f + 1])
    return rep, lags, fwd, bwd


def line_kinds(lags, fwd, bwd, gap=RETURN_GAP_S, start=0):
    """Per frame, from ``line_chains``: on a long line (long), a return (ret) and a return to a frame before ``start``
    (ret_prompt); restate is long & ~ret. A line of n frames at lag P leaves P - n frames of other music between the
    earlier passage and the repeat (see ``repetition_stats``); it returns when that is at least ``gap`` seconds. A
    frame also on a long line nearer than that restates."""
    T, min_line = len(lags), int(LONG_S / HOP)
    long, ret, ret_prompt = np.zeros(T, bool), np.zeros(T, bool), np.zeros(T, bool)
    for f in range(T):
        if lags[f] is None:
            continue
        n = fwd[f] + bwd[f] - 1
        on = n >= min_line
        if not on.any():
            continue
        long[f] = True
        hit = on & (lags[f] - n >= gap / HOP)
        # in A A A A the last A lies 20 s past the first, but what lies between is A itself
        if hit.any() and not (on & ~hit).any():
            ret[f] = True
            ret_prompt[f] = bool((f - lags[f][hit] < start).any())
    return long, ret, ret_prompt


def repetition(X, live, L, tau_line, tau_static, start=0, exclude_static=False):
    """cover / far / loop / static over the live frames from ``start`` on; the matrices for a picture; each
    frame's best line contrast against earlier frames."""
    E, Es, raw = enhanced_ssm(X, X, L)
    return repetition_stats(E, Es, raw, live, L, tau_line, tau_static, start, exclude_static)


def repetition_stats(E, Es, raw, live, L, tau_line, tau_static, start=0, exclude_static=False, block=None,
                     gap=RETURN_GAP_S):
    """The statistics of ``repetition`` from precomputed matrices (so several variants share one SSM).

    return / restate split long: a frame on a long line at lag P returns if the line leaves at least ``gap`` seconds
    of other music between the earlier passage's end and the repeat's start, P - n frames for a line of n frames
    (a path half overlapping a repeat already matches, so a line spans about the repeated passage itself: for an
    exact copy P - n is about 1 s short of the true gap). With the lag of the frame itself: under a tempo
    difference the lag drifts along the line, and the gap is read with the lag at that frame. A frame that is also
    on a long line nearer than ``gap`` restates: in A A A A the last A lies two copies past the first, but the
    music between them is A again, not other music. prompt_return: a return whose earlier frame (the path's
    centre) lies before ``start``. A line's ends are fuzzy by a second or two, so a return of material just after
    ``start`` can count its first few frames, and one of material ending just before it can miss its last few.

    exclude_static: a match of frame i to an earlier frame j does not count as a repeat when the pair lies
    inside a block (static similarity of (i, j) above tau_static). The line contrast keeps most blocks out,
    but not a short ostinato played over and over: run backwards it no longer matches, so its contrast is
    high, and a sample stuck in one figure then counts almost every frame as repeating -- and as far, long
    and looping. With the exclusion, cover / far / long / loop measure repetition outside blocks; static is
    unchanged. ``block`` (a T x T bool tensor) replaces this path's own block test, e.g. by the union over
    path lengths, as score_notes uses: a short figure can be a block at 8 s yet slip under the 4 s threshold."""
    T = len(E)
    i, j = torch.arange(T)[:, None], torch.arange(T)[None, :]
    earlier = j <= i - L
    Em = torch.where(earlier, E, torch.full_like(E, -1.0))
    best = Em.max(1).values
    static = (torch.where(earlier, Es, torch.full_like(Es, -1.0)).max(1).values > tau_static).numpy()
    R = Em > tau_line
    if exclude_static:
        R = R & ~(Es > tau_static if block is None else block)
    far = (R & ((i - j) >= int(FAR_S / HOP))).any(1).numpy()
    # Every lag at which a frame repeats, not only its best: a passage heard three times matches both earlier
    # copies about equally, and which one scores highest is noise (or, for exact copies, a tie).
    rep, lags, fwd, bwd = line_chains(R.numpy())     # rep == best > tau_line without the exclusion
    long, ret, ret_prompt = line_kinds(lags, fwd, bwd, gap, start)
    restate = long & ~ret
    # loop: for some lag P the frame repeats, the frame P before repeats at a lag within 2 frames of P too
    loop = np.zeros(T, bool)
    for f in np.where(rep)[0]:
        for P in lags[f]:
            g = f - P
            if rep[g] and near(np.array([P]), lags[g], 2)[0]:
                loop[f] = True
                break
    sel = np.zeros(T, bool)
    sel[start:] = True
    sel &= live
    n = int(sel.sum())
    nan = float("nan")
    share = lambda m: float(m[sel].mean()) if n else nan
    stats = dict(frames=n, cover=share(rep), far=share(far),
                 loop=float(loop[sel].sum() / max(rep[sel].sum(), 1)) if n else nan,
                 static=share(static), long=share(long), **{"return": share(ret)}, restate=share(restate),
                 prompt_return=share(ret_prompt))
    return stats, (raw.numpy(), E.numpy(), R.numpy(), (Es > tau_static).numpy() & earlier.numpy()), best.numpy()


def path_matrices(notes, t_end, paths=None, shift=()):
    """Features once, then (E, Es, raw) per path length -- (E, Es, raw, transposition) for the paths named in
    ``shift`` (see enhanced_ssm) -- and the union over paths of the block pairs."""
    paths = paths or PATHS
    X, live = features(notes, t_end=t_end)
    mats = {name: enhanced_ssm(X, X, L, shift=name in shift) for name, (L, _, _) in paths.items()}
    block = None
    for name, (_, _, tau_static) in paths.items():
        b = mats[name][1] > tau_static
        block = b if block is None else block | b
    return live, mats, block


# ----------------------------------------------------------------------------- scoring

def score_notes_both(notes, t_from, t_to, paths=None, gap=RETURN_GAP_S):
    """{"main": {path: stats}, "orig": {path: stats}}. main excludes matches inside a static block at either path
    length (see ``repetition_stats``); orig keeps them. One SSM per path length serves both."""
    paths = paths or PATHS
    live, mats, block = path_matrices(notes, t_to, paths)
    out = {"main": {}, "orig": {}}
    for name, (L, tau_line, tau_static) in paths.items():
        E, Es, raw = mats[name]
        for key, excl in (("main", True), ("orig", False)):
            out[key][name], _, _ = repetition_stats(E, Es, raw, live, L, tau_line, tau_static,
                                                    start=int(t_from / HOP), exclude_static=excl, block=block, gap=gap)
    return out


def metric_names(paths=None):
    """Column names of ``score_notes``: <path>_<stat> (main), then orig_<path>_<stat> (static blocks included;
    static itself is the same in both and is not repeated)."""
    paths = paths or PATHS
    main = [f"{p}_{s}" for p in paths for s in STATS]
    return main + [f"orig_{p}_{s}" for p in paths for s in STATS if s != "static"]


def score_notes(notes, end=None, start=0.0, crop=None, paths=None, gap=RETURN_GAP_S):
    """Repetition measures of one piece, as a flat dict.

    notes  (onset seconds, pitch 0-127, velocity 1-127) tuples, e.g. from ``midi_notes``
    end    duration scored over; default: last onset + 1 s
    start  score only frames from this time on (matched against everything before it, e.g. a prompt)
    crop   keep the first ``crop`` seconds: notes with onset < crop - 1 s, scored over crop seconds (how the real
           reference excerpts are cut, so that a whole sample and a crop of the same length are measured alike)
    paths  thresholds {name: (frames, tau, tau_static)}; default PATHS
    gap    seconds of other music a long repeat needs after its earlier passage to count as a return (RETURN_GAP_S)

    Returns seconds (= end), notes, frames (scored), silent_share (share of the duration in gaps > 5 s between
    onsets), then the columns of ``metric_names``."""
    paths = paths or PATHS
    if crop is not None:
        notes = [n for n in notes if n[0] < crop - 1.0]
        end = crop
    out = dict(seconds=float("nan"), notes=len(notes), frames=0, silent_share=float("nan"))
    if not notes:
        return {**out, **{c: float("nan") for c in metric_names(paths)}}
    end = end if end is not None else max(n[0] for n in notes) + 1.0
    on = np.sort([n[0] for n in notes])              # notes may come unordered, e.g. merged from several tracks
    gaps = np.diff(np.concatenate([[0.0], on, [end]]))
    st = score_notes_both(notes, start, end, paths, gap)
    out.update(seconds=end, frames=st["main"][next(iter(paths))]["frames"],
               silent_share=float(gaps[gaps > SILENT_GAP].sum() / end))
    out.update({f"{p}_{s}": st["main"][p][s] for p in paths for s in STATS})
    out.update({f"orig_{p}_{s}": st["orig"][p][s] for p in paths for s in STATS if s != "static"})
    return out


def score_file(path, start=0.0, crop=None, paths=None, gap=RETURN_GAP_S):
    """``score_notes`` of a MIDI file."""
    return score_notes(midi_notes(path), start=start, crop=crop, paths=paths, gap=gap)


def load_thresholds(path):
    """PATHS from a JSON written by ``calibrate --out``: {name: {"frames": L, "tau": .., "tau_static": ..}}."""
    if path is None:
        return dict(PATHS)
    with open(path) as f:
        d = json.load(f)
    return {k: (int(v["frames"]), float(v["tau"]), float(v["tau_static"])) for k, v in d.items()}


def thresholds_id(paths):
    """The thresholds as compact JSON (the format of ``calibrate --out``). The batch scripts store it with every
    score, so a cached score is reused only under the thresholds it was computed with."""
    return json.dumps({k: dict(frames=int(L), tau=float(t), tau_static=float(ts)) for k, (L, t, ts) in paths.items()},
                      separators=(",", ":"))


# ----------------------------------------------------------------------------- batch scoring

def one_thread():
    """Pool initializer: one BLAS / torch thread per worker (otherwise every worker starts one thread per core)."""
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(1)


def expand_inputs(inputs):
    """[(group, file)] for files and directories (searched recursively for .mid / .midi); ``name=path`` sets the
    group, otherwise it is the directory as given (for a file: its directory)."""
    out = []
    for arg in inputs:
        group, path = arg.split("=", 1) if "=" in arg and not os.path.exists(arg) else (None, arg)
        if os.path.isdir(path):
            files = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                           if f.lower().endswith(MIDI_EXT))
            if not files:
                sys.exit(f"no .mid / .midi files under {path}")
            out += [(group or path.rstrip("/"), f) for f in files]
        elif os.path.isfile(path):
            out.append((group or os.path.dirname(path) or ".", path))
        else:
            sys.exit(f"not found: {path}")
    return out


def read_rows(path, ids=()):
    """A CSV of scores, with the identifier columns ``ids`` kept as the strings written (otherwise pandas reads a
    group 123 or 007 as a number, and NA or None as missing)."""
    import pandas as pd
    return pd.read_csv(path, float_precision="round_trip", converters={c: str for c in ids})


def run_pool(fn, jobs, key, path, procs, label="", ids=()):
    """Run fn on the jobs whose key is not yet in the CSV at ``path``, appending each result row as it finishes (so
    an interrupted run resumes where it stopped), and return all rows of the CSV as a DataFrame. ``key`` maps a job
    tuple or a CSV row (dict) to the same hashable key; ``ids`` are the CSV columns read back as strings for it."""
    done, header = set(), None
    if path and os.path.exists(path) and os.path.getsize(path) > 0:   # empty: a run that stopped before any row
        old = read_rows(path, ids)
        done, header = {key(r) for r in old.to_dict("records")}, list(old.columns)
    todo = [j for j in jobs if key(j) not in done]
    random.Random(0).shuffle(todo)                      # spread the long (memory-heavy) items over the workers
    print(f"{label}{len(jobs)} items, {len(jobs) - len(todo)} already in {path}, {len(todo)} to score",
          file=sys.stderr, flush=True)
    rows = []
    if todo:
        with Pool(max(1, min(procs, len(todo))), initializer=one_thread) as pool, open(path, "a", newline="") as fh:
            w = None
            for k, row in enumerate(pool.imap_unordered(fn, todo, chunksize=1), 1):
                if w is None:
                    if header is not None and header != list(row):
                        sys.exit(f"{path} has other columns than these scores (written by an older SSRR, or with "
                                 f"other path names in --thresholds): use a new output file")
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    if header is None:
                        w.writeheader()
                w.writerow(row)
                if k % 50 == 0 or k == len(todo):
                    fh.flush()
                    print(f"  {label}{k}/{len(todo)}", file=sys.stderr, flush=True)
    return read_rows(path, ids)


SCORE_IDS = ("group", "file", "thresholds")             # identifier columns of the score CSV


def _score_job(job):
    group, path, start, crop, paths, gap = job
    return dict(group=group, file=path, start=start, crop=crop if crop is not None else float("nan"),
                **score_file(path, start=start, crop=crop, paths=paths, gap=gap), gap=gap,
                thresholds=thresholds_id(paths))


def summarize(df, cols, by="group"):
    """Markdown table: per group, n, median seconds, then mean ± SD (ddof=1) over the files of each column."""
    lines = [f"| {by} | n | seconds (median) | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for g, x in df.groupby(by, sort=False):
        cells = [f"{100 * x[c].mean():.1f}% ± {100 * x[c].std(ddof=1):.1f}" if len(x) > 1 else f"{100 * x[c].mean():.1f}%"
                 for c in cols]
        lines.append(f"| {g} | {len(x)} | {x.seconds.median():.0f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_score(args):
    paths = load_thresholds(args.thresholds)
    items = expand_inputs(args.inputs)
    jobs = [(g, f, args.start, args.crop, paths, args.gap) for g, f in items]
    out = args.out
    if out is None:
        import tempfile
        out = os.path.join(tempfile.mkdtemp(prefix="ssrr_"), "scores.csv")
    def key(j):
        g, f, s, c, t, gap = ((j["group"], j["file"], j["start"], j["crop"], j.get("thresholds"), j.get("gap"))
                              if isinstance(j, dict) else (*j[:4], thresholds_id(j[4]), j[5]))
        return (g, f, round(float(s), 6), -1.0 if c is None or np.isnan(c) else round(float(c), 6), t,
                None if gap is None else round(float(gap), 6))      # None: a row from before --gap, never reused
    df = run_pool(_score_job, jobs, key, out, args.procs, ids=SCORE_IDS)
    want = {key(j) for j in jobs}         # the CSV may hold other files, or other --start / --crop / --thresholds / --gap
    df = df[[key(r) in want for r in df.to_dict("records")]].drop_duplicates(["group", "file"])
    show = [f"{p}_{s}" for p in paths for s in STATS if p == "phrase" or s == "cover"]
    print(summarize(df, show))
    if args.out is None:
        print(f"\nper-file scores: {out}", file=sys.stderr)


# ----------------------------------------------------------------------------- calibrate

def exact_repeat_frames(notes, min_lag_s):
    """Frames holding a chord inside an 8-chord passage (one chord may differ) that occurred >= min_lag_s earlier."""
    chords, times, start, cur = [], [], None, []
    for t, p, _ in sorted(notes):
        if start is None or t - start > 0.035:
            if cur:
                chords.append(frozenset(cur))
                times.append(start)
            start, cur = t, []
        cur.append(p)
    if cur:
        chords.append(frozenset(cur))
        times.append(start)
    first, frames = {}, set()
    for s in range(len(chords) - 7):
        w = chords[s:s + 8]
        keys = [tuple(c if i != j else None for i, c in enumerate(w)) for j in range(8)]
        prev = [first[k] for k in keys if k in first and first[k] <= s - 8]
        if prev and times[s] - times[min(prev)] >= min_lag_s:
            frames.update(int(times[c] / HOP) for c in range(s, s + 8))
        for k in keys:
            first.setdefault(k, s)
    return frames


def calibration_pieces(metadata, split):
    """MIDI paths of a split and a work index per file, from a MAESTRO-style CSV (columns midi_filename, relative to
    the CSV's directory; split; canonical_composer; canonical_title). Performances with the same composer and title
    share a work index."""
    root = os.path.dirname(os.path.abspath(metadata))
    with open(metadata, newline="") as f:
        rows = [r for r in csv.DictReader(f) if split == "all" or r["split"] == split]
    if not rows:
        sys.exit(f"no performances in split {split!r} of {metadata}")
    files = [os.path.join(root, r["midi_filename"]) for r in rows]
    labels = [f"{r['canonical_composer'].strip().lower()}|{r['canonical_title'].strip().lower()}" for r in rows]
    return files, np.unique(labels, return_inverse=True)[1]


def cmd_calibrate(args):
    """tau for each path length: a frame of one piece scored against a piece of a different work placed before it;
    tau = the (1 - fpr) quantile of these best line contrasts (and of the static similarities for tau_static)."""
    files, groups = calibration_pieces(args.metadata, args.split)
    if args.max_files and args.max_files < len(files):   # quick check on a random subset
        keep = np.sort(np.random.default_rng(0).choice(len(files), args.max_files, replace=False))
        files, groups = [files[i] for i in keep], groups[keep]
    cap = int(args.max_seconds / HOP)
    # performances can run past 30 min: every piece is cut to max_seconds, for the pairs and the statistics
    notes = [[n for n in midi_notes(f) if n[0] < args.max_seconds] for f in files]
    if len(np.unique(groups)) < 2:
        sys.exit("calibration needs pieces of at least two different works")
    rng, pairs = np.random.default_rng(0), []
    while len(pairs) < args.pairs:
        a, b = rng.choice(len(files), 2, replace=False)
        if groups[a] != groups[b]:
            pairs.append((a, b))
    print(f"{len(files)} pieces in split {args.split} of {args.metadata}; {args.pairs} pairs of different works, "
          f"each cut to {args.max_seconds:.0f} s; false-positive rate {args.fpr:.0%}")
    result = {}
    for name, (L, _, _) in PATHS.items():
        fp_line, fp_static = [], []
        for a, b in pairs:
            XA, _ = features(notes[a])
            XB, lB = features(notes[b])
            E, Es, _ = enhanced_ssm(XB[:cap], XA[:cap], L)
            fp_line.append(E.max(1).values.numpy()[lB[:cap]])
            fp_static.append(Es.max(1).values.numpy()[lB[:cap]])
        tau = float(np.quantile(np.concatenate(fp_line), 1 - args.fpr))
        tau_static = float(np.quantile(np.concatenate(fp_static), 1 - args.fpr))
        cover, static, hit, total = [], [], 0, 0
        for n in notes:
            X, live = features(n)
            st, _, best = repetition(X, live, L, tau, tau_static)
            cover.append(st["cover"])
            static.append(st["static"])
            ex = [f for f in exact_repeat_frames(n, L * HOP) if f < len(X) and live[f]]
            hit += int(sum(best[f] > tau for f in ex))
            total += len(ex)
        result[name] = dict(frames=L, tau=round(tau, 3), tau_static=round(tau_static, 3))
        print(f"{name} ({L * HOP:.0f} s paths): tau {tau:.3f}, static tau {tau_static:.3f}; {np.nanmean(cover):.1%} of "
              f"frames repeat earlier material, {np.nanmean(static):.1%} static; recall of exact repeats "
              f"{hit / max(total, 1):.1%} ({total} frames)", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"thresholds written to {args.out} (use: ssrr.py score --thresholds {args.out})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score MIDI files or directories")
    s.add_argument("inputs", nargs="+", help="MIDI files or directories (searched recursively); name=path sets the "
                                             "group name")
    s.add_argument("--out", default=None, help="per-file scores CSV; rows already there are kept and not rescored")
    s.add_argument("--procs", type=int, default=os.cpu_count() // 2 or 1, help="worker processes")
    s.add_argument("--start", type=float, default=0.0, help="score only frames from this time (s) on")
    s.add_argument("--crop", type=float, default=None, help="score only the first CROP seconds of every file")
    s.add_argument("--thresholds", default=None, help="JSON from 'calibrate --out' (default: built-in PATHS)")
    s.add_argument("--gap", type=float, default=RETURN_GAP_S,
                   help="seconds of other music between a long repeat and its earlier passage for it to count as a "
                        "return rather than a restatement (default %(default)s)")
    c = sub.add_parser("calibrate", help="thresholds for each path length, on pairs of unrelated pieces")
    c.add_argument("--metadata", required=True, help="MAESTRO-style CSV, e.g. maestro-v3.0.0.csv")
    c.add_argument("--split", default="validation", help="value of the CSV's split column, or 'all'")
    c.add_argument("--max_files", type=int, default=None, help="random subset of the split, for a quick check")
    c.add_argument("--pairs", type=int, default=60)
    c.add_argument("--fpr", type=float, default=0.02, help="false-positive rate on unrelated pairs")
    c.add_argument("--max_seconds", type=float, default=300.0)
    c.add_argument("--threads", type=int, default=None, help="torch threads")
    c.add_argument("--out", default=None, help="write the thresholds here as JSON")
    args = ap.parse_args()
    if args.cmd == "score":
        cmd_score(args)
    else:
        if args.threads:
            torch.set_num_threads(args.threads)
        cmd_calibrate(args)


if __name__ == "__main__":
    main()
