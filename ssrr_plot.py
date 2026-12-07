#!/usr/bin/env python3
"""Self-similarity pictures of MIDI files, side by side, as SSRR sees them.

Each panel: upper triangle = the path-enhanced self-similarity the measure starts from (cosine similarity of the
0.25 s onset frames averaged along paths at slopes 0.66-1.5, max over the 12 transpositions; darker = more similar,
one scale for all panels); lower triangle = what the measure finds: pairs (i, j), j <= i - path, that count as a repeat
of earlier material (line contrast above tau, outside static blocks), and pairs inside a static block (static
similarity above tau_static). Overlay pixels are dilated by one frame for visibility only.

Usage:
    python ssrr_plot.py a.mid b.mid [--labels "model A" "model B"] [--out figures/ssm] [--path phrase|motif]
Writes <out>.png and <out>.pdf.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import ssrr  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#c2c2c2"
REPEAT, STATIC = "#257de0", "#f47230"


def matrices(path, name, paths):
    """Enhanced similarity (diagonal direction), repeat and static masks, the stats, and the duration of one file."""
    notes = ssrr.midi_notes(path)
    if not notes:
        raise SystemExit(f"{path} has no notes")
    t_end = max(n[0] for n in notes) + 1.0
    live, mats, block = ssrr.path_matrices(notes, t_end, paths)
    L, tau, tau_s = paths[name]
    E, Es, raw = mats[name]
    st, (_, _, R, St), _ = ssrr.repetition_stats(E, Es, raw, live, L, tau, tau_s, exclude_static=True, block=block)
    X = torch.from_numpy(ssrr.features(notes, t_end)[0])
    D = None
    for k in ssrr.SHIFTS:
        d = ssrr.enhance(X @ ssrr.transpose(X, k).T, L, 1)
        D = d if D is None else torch.maximum(D, d)
    return D.numpy(), R, St, st, t_end


def dilate(m):
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return F.max_pool2d(t, 3, stride=1, padding=1)[0, 0].numpy() > 0


def panel(ax, title, D, R, St, st, t_end, vmax):
    T = len(D)
    ext = (0, T * ssrr.HOP, T * ssrr.HOP, 0)
    up = np.full((T, T), np.nan)
    iu = np.triu_indices(T, 0)
    up[iu] = D[iu]
    gray = LinearSegmentedColormap.from_list("ink", ["#ffffff", INK])
    gray.set_bad((0, 0, 0, 0))
    im = ax.imshow(up, cmap=gray, vmin=0, vmax=vmax, extent=ext, interpolation="antialiased", aspect="equal")
    low = np.zeros((T, T))
    low[dilate(St)] = 1
    low[dilate(R)] = 2                            # repeats drawn over static where both are present
    low[np.triu_indices(T, 0)] = 0
    ax.imshow(np.where(low == 0, np.nan, low), cmap=ListedColormap([STATIC, REPEAT]), vmin=0.5, vmax=2.5, extent=ext,
              interpolation="nearest", aspect="equal")
    ax.plot([0, T * ssrr.HOP], [0, T * ssrr.HOP], color=GRID, lw=0.6)
    span = T * ssrr.HOP
    step = next(s for s in (10, 25, 50, 100, 200, 500, 1000) if span / s <= 8)
    ticks = np.arange(0, span + 1e-6, step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(colors=INK2, labelsize=7, length=2)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_xlabel("time (s)", fontsize=8, color=INK2)
    ax.set_ylabel("time (s)", fontsize=8, color=INK2)
    ax.set_title(f"{title} ({t_end:.0f} s)\nrepetition {st['cover']:.1%}, static {st['static']:.1%}",
                 fontsize=8.5, color=INK, loc="left")
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="MIDI files, one panel each")
    ap.add_argument("--labels", nargs="+", default=None, help="panel titles (default: file names)")
    ap.add_argument("--path", default="phrase", help="path length to show: phrase (8 s) or motif (4 s)")
    ap.add_argument("--thresholds", default=None, help="JSON from 'ssrr.py calibrate --out'")
    ap.add_argument("--out", default="ssm", help="output prefix: writes <out>.png and <out>.pdf")
    args = ap.parse_args()
    paths = ssrr.load_thresholds(args.thresholds)
    labels = args.labels or [os.path.basename(f) for f in args.files]
    if len(labels) != len(args.files):
        raise SystemExit("give one label per file")
    mats = [matrices(f, args.path, paths) for f in args.files]
    vmax = max(float(np.percentile(m[0][np.triu_indices(len(m[0]), 1)], 99.5)) for m in mats)

    plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans"] + plt.rcParams["font.sans-serif"]
    plt.rcParams["font.family"] = "sans-serif"
    n = len(mats)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.0), constrained_layout=True, squeeze=False)
    for ax, lab, m in zip(axes[0], labels, mats):
        im = panel(ax, lab, *m, vmax)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, pad=0.01)
    cb.set_label("path-enhanced similarity (upper triangle)", fontsize=7.5, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_edgecolor(GRID)
    L = paths[args.path][0]
    fig.legend(handles=[Patch(color=REPEAT, label=f"lower triangle: repeat of earlier material ({L * ssrr.HOP:.0f} s path)"),
                        Patch(color=STATIC, label="lower triangle: static block")],
               loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, frameon=False, fontsize=7.5)
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight")
    for f, lab, m in zip(args.files, labels, mats):
        st = m[3]
        print(f"{lab}: {m[4]:.0f} s, {args.path} cover {st['cover']:.1%}, far {st['far']:.1%}, long {st['long']:.1%}, "
              f"loop {st['loop']:.1%}, static {st['static']:.1%}")
    print(f"saved {args.out}.png and {args.out}.pdf")


if __name__ == "__main__":
    main()
