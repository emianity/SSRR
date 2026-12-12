#!/usr/bin/env python3
"""Duration-matched real reference for SSRR scores.

A longer excerpt holds more repetition, so a sample's repetition rate means little on its own. This script sets every
scored sample against real performances of the same duration:

  Bins     sample durations (seconds = last onset + 1 s, as ``ssrr.py score`` measures them) are assigned to bins
           60 * (1 + --bin)^m s on a log scale (with the default 0.05, a sample is within 2.5% of its bin centre).
           --bin 0 matches every sample's exact duration instead (one reference set per sample: slower).
  Pieces   the reference performances lasting at least --min_seconds, put once in a fixed random order (--seed).
           For each bin, the first --real_pieces of them whose MIDI lasts at least the bin duration are cut at their
           start to that duration (onsets < duration - 1 s) and scored the same way as the samples.
           Bins with fewer than --min_real such performances get no reference (their samples are counted as no_real).

Reference: a MAESTRO-style CSV (midi_filename relative to the CSV's directory; a duration column, if present, is used
for the --min_seconds filter, otherwise the MIDI end), a directory holding maestro-v3.0.0.csv, or any directory of
MIDI files (searched recursively).

Per sample, for every measure: <measure>_real (mean over the bin's real excerpts) and <measure>_pct (percentile of the
sample among them: share of real excerpts strictly below it, in %). Per group: mean ± SD (ddof=1) over samples, the
real mean, how many samples lie above their real mean, and the median percentile.

Real excerpts are cached in <out>/real.csv (and MIDI ends in <out>/reference_pieces.csv): a rerun, or a later run
with more samples, scores only the excerpts it does not have yet. Every row records its reference folder, thresholds
and --gap, so a run with another --reference, other --thresholds or another --gap scores its own excerpts (and uses
only the rows of SCORES under the same thresholds and gap).

Outputs: <out>/{reference_pieces.csv, real.csv, per_sample.csv, summary.csv, summary.md}

Usage:
    python ssrr.py score samples/ --out scores.csv
    python ssrr_reference.py scores.csv --reference /data/maestro-v3.0.0 --out reference/ [--procs 16]
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import ssrr


def midi_end(path):
    """Last onset + 1 s: the length a whole sample is scored over."""
    notes = ssrr.midi_notes(path)
    return max(n[0] for n in notes) + 1.0 if notes else 0.0


def reference_order(reference, min_seconds, seed, procs, cache):
    """(root, DataFrame [midi_filename, midi_end]) of the reference performances >= min_seconds, in a fixed random
    order (pandas sample, random_state=seed)."""
    if os.path.isdir(reference) and os.path.exists(os.path.join(reference, "maestro-v3.0.0.csv")):
        reference = os.path.join(reference, "maestro-v3.0.0.csv")
    if os.path.isfile(reference):
        root = os.path.dirname(os.path.abspath(reference))
        meta = pd.read_csv(reference)
        if "duration" in meta:
            meta = meta[meta.duration >= min_seconds]
    elif os.path.isdir(reference):
        root = os.path.abspath(reference)
        files = sorted(os.path.relpath(f, root) for f in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                       if f.lower().endswith(ssrr.MIDI_EXT))
        if not files:
            sys.exit(f"no MIDI files under {reference}")
        meta = pd.DataFrame(dict(midi_filename=files))
    else:
        sys.exit(f"reference not found: {reference}")
    ends, kept = {}, False          # the cache may hold other reference folders, with the same file names
    if os.path.exists(cache) and os.path.getsize(cache) > 0:
        c = ssrr.read_rows(cache, ("root", "midi_filename"))
        if "root" in c:             # an older cache does not say which folder its files are in: read them again
            kept, c = True, c[c.root == root]
            ends = dict(zip(c.midi_filename, c.midi_end))
    todo = [m for m in meta.midi_filename if m not in ends]
    if todo:
        print(f"reading the MIDI end of {len(todo)} reference performances", file=sys.stderr, flush=True)
        with Pool(max(1, min(procs, len(todo))), initializer=ssrr.one_thread) as pool:
            new = pool.map(midi_end, [os.path.join(root, m) for m in todo], chunksize=8)
        ends.update(zip(todo, new))
        pd.DataFrame(dict(root=root, midi_filename=todo, midi_end=new)).to_csv(
            cache, mode="a" if kept else "w", header=not kept, index=False)
    meta = meta.assign(midi_end=meta.midi_filename.map(ends))
    if "duration" not in meta:
        meta = meta[meta.midi_end >= min_seconds]
    return root, meta.sample(frac=1, random_state=seed)[["midi_filename", "midi_end"]].reset_index(drop=True)


def bin_of(seconds, width):
    """Bin centre (s) of each duration: 60 * (1 + width)^m with m rounded in log space; width 0 = the duration."""
    seconds = np.asarray(seconds, float)
    if width == 0:
        return seconds
    k = np.round(np.log(seconds / 60.0) / np.log1p(width))
    return np.round(60.0 * (1 + width) ** k, 3)


def _real_job(job):
    root, piece, length, paths, gap = job
    return dict(piece=piece, length=length,
                **ssrr.score_file(os.path.join(root, piece), crop=length, paths=paths, gap=gap), gap=gap,
                thresholds=ssrr.thresholds_id(paths), root=root)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", help="per-file CSV written by 'ssrr.py score --out'")
    ap.add_argument("--reference", required=True,
                    help="MAESTRO root (with maestro-v3.0.0.csv), a MAESTRO-style CSV, or a directory of MIDI files")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--bin", type=float, default=0.05, help="relative bin width; 0 = each sample's exact duration")
    ap.add_argument("--real_pieces", type=int, default=200, help="real excerpts per bin")
    ap.add_argument("--min_real", type=int, default=20, help="bins with fewer real excerpts get no reference")
    ap.add_argument("--min_seconds", type=float, default=270.0, help="reference performances at least this long")
    ap.add_argument("--seed", type=int, default=0, help="order of the reference performances")
    ap.add_argument("--procs", type=int, default=os.cpu_count() // 2 or 1)
    ap.add_argument("--thresholds", default=None, help="JSON from 'ssrr.py calibrate --out' (as used for the scores)")
    ap.add_argument("--gap", type=float, default=ssrr.RETURN_GAP_S,
                    help="the --gap of the scores to use, and to score the real excerpts with (default %(default)s)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    paths = ssrr.load_thresholds(args.thresholds)
    cols = [f"{p}_{s}" for p in paths for s in ssrr.STATS]

    gen = ssrr.read_rows(args.scores, ssrr.SCORE_IDS)
    if "thresholds" in gen:                         # the scores CSV may hold scores under several thresholds
        gen = gen[gen.thresholds == ssrr.thresholds_id(paths)]
        if gen.empty:
            sys.exit(f"no scores in {args.scores} under these thresholds: pass the --thresholds used for the scores")
    if "gap" not in gen:
        sys.exit(f"{args.scores} was written by SSRR before 0.3.0, without return and restate: score the samples again")
    gen = gen[np.isclose(gen.gap, args.gap)]
    if gen.empty:
        sys.exit(f"no scores in {args.scores} under --gap {args.gap:g}: pass the --gap used for the scores")
    if (gen["start"] != 0).any():
        sys.exit("scores with --start > 0 cover only part of each sample; score whole samples for the reference")
    gen = gen[gen.notes > 0].copy()
    gen["bin"] = bin_of(gen.seconds, args.bin)

    root, order = reference_order(args.reference, args.min_seconds, args.seed, args.procs,
                                  os.path.join(args.out, "reference_pieces.csv"))
    pieces = {c: list(order[order.midi_end >= c].midi_filename.iloc[:args.real_pieces]) for c in sorted(gen.bin.unique())}
    jobs = [(root, p, c, paths, args.gap) for c, ps in pieces.items() if len(ps) >= args.min_real for p in ps]

    def key(j):                                 # a row from before --gap has none, and is never reused
        if isinstance(j, dict):
            gap = j.get("gap")
            return (j.get("root"), j["piece"], round(j["length"], 6), j.get("thresholds"),
                    None if gap is None or gap != gap else round(float(gap), 6))
        return j[0], j[1], round(j[2], 6), ssrr.thresholds_id(j[3]), round(float(j[4]), 6)
    if jobs:
        real = ssrr.run_pool(_real_job, jobs, key, os.path.join(args.out, "real.csv"), args.procs, "real excerpts: ",
                             ids=("piece", "thresholds", "root"))
        want = {key(j) for j in jobs}
        real = real[[key(r) in want for r in real.to_dict("records")]].drop_duplicates(["piece", "length"])
    else:
        print(f"no bin has {args.min_real} reference performances long enough: every sample is counted as no real",
              file=sys.stderr, flush=True)
        real = pd.DataFrame(columns=["piece", "length", *cols], dtype=float)
    assert len(real) == len(jobs), (len(real), len(jobs))
    real["bin"] = real.length.round(6)
    rb = {round(c, 6): g for c, g in real.groupby("bin")}

    gen["n_real"] = [len(rb[round(b, 6)]) if round(b, 6) in rb else 0 for b in gen.bin]
    for c in cols:
        gen[f"{c}_real"] = [rb[round(b, 6)][c].mean() if round(b, 6) in rb else np.nan for b in gen.bin]
        gen[f"{c}_pct"] = [100 * (rb[round(b, 6)][c] < v).mean() if round(b, 6) in rb and not np.isnan(v) else np.nan
                           for b, v in zip(gen.bin, gen[c])]
    gen.to_csv(os.path.join(args.out, "per_sample.csv"), index=False)

    rows = []
    for g, x in gen.groupby("group", sort=False):
        hr = x[x.n_real > 0]
        row = dict(group=g, samples=len(x), seconds_median=x.seconds.median(), no_real=int((x.n_real == 0).sum()))
        for c in cols:
            row.update({c: x[c].mean(), f"{c}_sd": x[c].std(ddof=1), f"{c}_real": hr[f"{c}_real"].mean(),
                        f"{c}_gt_real": int((hr[c] > hr[f"{c}_real"]).sum()), f"{c}_pct": hr[f"{c}_pct"].median()})
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    nb = sorted(rb)
    show = [c for c in cols if c.startswith("phrase_") or c == "motif_cover"]
    md = ["# SSRR: samples vs. real performances of the same duration", "",
          f"Reference: {args.reference}, performances >= {args.min_seconds:.0f} s in a fixed order (seed {args.seed}); "
          + (f"bins 60 x {1 + args.bin}^m s" if args.bin else "each sample's exact duration")
          + f", up to {args.real_pieces} excerpts each ({len(nb)} lengths with >= {args.min_real} excerpts"
          + (f", {nb[0]:.0f}-{nb[-1]:.0f} s" if nb else "") + f"; {len(real)} excerpts). "
          "gen: mean ± SD (ddof=1) over the samples of a group; real: mean of the samples' real means; "
          ">real: samples above their real mean; pct: median percentile among the real excerpts. "
          "loop is a share of the repeating frames, the others shares of the scored 0.25 s frames. "
          f"long = return (at least {args.gap:g} s of other music since the earlier passage) + restate.", "",
          "| Group | Samples | Seconds (median) | No real | " + " | ".join(
              f"{c} gen | real | >real | pct" for c in show) + " |",
          "|---|---|---|---|" + "---|" * (4 * len(show))]
    for r in summ.to_dict("records"):
        n = r["samples"] - r["no_real"]
        cells = [f"{100 * r[c]:.1f}% ± {100 * r[f'{c}_sd']:.1f} | {100 * r[f'{c}_real']:.1f}% | "
                 f"{r[f'{c}_gt_real']}/{n} | {r[f'{c}_pct']:.0f}" for c in show]
        md.append(f"| {r['group']} | {r['samples']} | {r['seconds_median']:.0f} | {r['no_real']} | " + " | ".join(cells) + " |")
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
