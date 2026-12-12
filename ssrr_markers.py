#!/usr/bin/env python3
"""Mark the sections SSRR finds in MIDI files, as MIDI marker events in copies of the files.

Sections, on the phrase path (8 s), from the matches with static blocks included (orig_phrase_long): a figure
that repeats is marked as a repeat even where it also forms a static block. Each marker starts with "SSRR ", so
that it is told apart from the file's own markers:

  Return of a-b    a passage of at least 8 s that repeats earlier material after other music: a chain of repeating
                   frames at a steady lag, at least --gap (8 s) after the earlier passage ends (A ... A). A path
                   that half overlaps a repeat already matches, so the chain spans about the repeated passage itself.
                   a-b (m:ss) is the earlier passage; several are listed when the passage repeats more than one
                   earlier occurrence (passages under 2 s only when there is nothing longer). A transposed repeat
                   says by how much: "0:03-0:15 (-3)" is that passage 3 semitones lower here. A repeat whose
                   transposition changes for at least 8 s is cut there into two sections.
  Restatement of a-b
                   the same, nearer than --gap to the earlier passage: a passage played again straight away (A A),
                   or a figure repeated back to back. A section is a Return when most of its frames return by the
                   rule of phrase_return (frame by frame, a frame also restating something restates), otherwise a
                   Restatement.
  Static           at least 8 s inside a static block and not in a repeat: one texture or harmony that goes on
                   unchanged. It starts where the block's first frame finds its earlier match (at most one path
                   back). Static blocks less than 2 s apart are one section.
  Other            everything else: new material, and repeats too short or too unsteady to count as long. An Other
                   stretch shorter than 2 s joins the section before it.

A marker is placed at the start of every section, and a text event at 0 s gives the piece's phrase scores. All
other events are kept as they are: the markers go into the first track, whose end is moved after the last marker.
A file marked by this script before gets its SSRR text and markers replaced, not doubled; its other markers stay.

Usage (ssrr-markers when installed):
    python ssrr_markers.py /data/maestro-v3.0.0 --out /data/maestro-v3.0.0-ssrr [--procs 32]

Writes <out>/<relative path> for every MIDI file under the input folder, and copies the input's top-level non-MIDI
files (e.g. MAESTRO's CSV, JSON and LICENSE). The input is never changed: --out must neither lie in it nor contain
it. <out>/sections.csv has one row per file as it is marked, with its scores and sections as JSON. A rerun under
the same thresholds and rules skips the files it lists, so an interrupted run resumes; under other thresholds or
rules (an older version of this script), every file is marked again.
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import sys

import mido
import numpy as np

import ssrr

MIN_STATIC_S = 8.0          # a static stretch shorter than this is left in Other
MIN_OTHER_S = 2.0           # an Other stretch shorter than this, between two sections, joins the section before
JOIN_LAG_S = 2.0            # long repeats at lags this close, with a gap of at most one path, are one repeat
SECTION_START_S = 4.0       # repeats starting this close together start one section
MAX_LISTED = 3              # earlier passages named in one marker (sections.csv keeps them all)
MIN_SHIFT_S = 8.0           # a transposition lasting less than this inside a repeat does not cut it
MIN_SOURCE_S = 2.0          # an earlier passage shorter than this is not named beside longer ones
RULES = "3"                 # the version of these rules: files marked under other rules are marked again
LEDGER = "sections.csv"     # in --out: one row per marked file, as it is marked now
OWN_TEXT = "SSRR phrase:"   # the text event this script writes
PREFIX = "SSRR "            # starts every marker it writes, so a rerun on a marked copy finds them
OWN_MARKER = re.compile(r"SSRR (Static|Other|Repeat of .*|Return of .*|Restatement of .*)")   # rules 2 wrote Repeat


def links(cur, prev, tol=2):
    """The pairs (index in cur, index in prev) of lags within tol of each other; cur and prev are sorted arrays of
    distinct integer lags."""
    ci, pi = [], []
    for d in range(-tol, tol + 1):
        k = np.searchsorted(prev, cur + d)
        ok = k < len(prev)
        hit = np.zeros(len(cur), bool)
        hit[ok] = prev[k[ok]] == cur[ok] + d
        ci.append(np.nonzero(hit)[0])
        pi.append(k[hit])
    return np.concatenate(ci), np.concatenate(pi)


def repeat_lines(R, min_len, E=None, K=None, tol=2):
    """The long repeats of the repeat matrix R (frame i repeats frame j), as lines [(first frame, last frame, lag
    there, lag there, transposition)]. A pair (frame, lag) is long when it lies on a chain of at least min_len frames
    whose lag moves by at most tol frames from one frame to the next: the rule of phrase_long. Long pairs at adjacent
    frames and lags within tol form one line, however the band of lags around a repeat merges and splits; a line's
    lag at a frame is the mean of its lags there. Its transposition at a frame is K's at its pair of highest line
    contrast E (0 without K), and the line is cut where that changes for at least MIN_SHIFT_S."""
    T = len(R)
    lags = [np.sort(f - np.nonzero(R[f])[0]) for f in range(T)]
    fwd = [np.ones(len(x), int) for x in lags]              # frames in the longest chain ending / starting here
    bwd = [np.ones(len(x), int) for x in lags]
    for f in range(1, T):
        if len(lags[f]) and len(lags[f - 1]):
            fwd[f] = 1 + ssrr.chain(lags[f], lags[f - 1], fwd[f - 1], tol)
    for f in range(T - 2, -1, -1):
        if len(lags[f]) and len(lags[f + 1]):
            bwd[f] = 1 + ssrr.chain(lags[f], lags[f + 1], bwd[f + 1], tol)
    parent = []                                 # union-find over line ids

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    frames, prev, prev_id = [], np.zeros(0, int), np.zeros(0, int)
    for f in range(T):
        cur = lags[f][fwd[f] + bwd[f] - 1 >= min_len]
        ids = np.full(len(cur), -1)
        ci, pi = links(cur, prev, tol)
        if len(ci):
            order = np.lexsort((pi, ci))
            ci, own = ci[order], prev_id[pi[order]]
            first = np.unique(ci, return_index=True)[1]
            head = np.repeat(own[first], np.diff(np.append(first, len(ci))))    # each lag joins its first link
            for a, b in set(zip(head[head != own].tolist(), own[head != own].tolist())):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            ids[ci[first]] = own[first]
        for k in np.nonzero(ids < 0)[0]:
            ids[k] = len(parent)
            parent.append(len(parent))
        if len(cur):
            u, inv = np.unique(ids, return_inverse=True)
            ids = np.array([find(c) for c in u])[inv]
            frames.append((f, cur, ids))
        prev, prev_id = cur, ids
    per = {}                                    # root: [(frame, mean lag, transposition)]
    for f, cur, ids in frames:
        u, inv = np.unique(ids, return_inverse=True)
        roots = np.array([find(c) for c in u])[inv]
        for r in np.unique(roots):
            lg = cur[roots == r]
            k = 0 if K is None else int(K[f, f - lg[np.argmax(E[f, f - lg])]])
            per.setdefault(r, []).append((f, float(lg.mean()), k))
    out = []
    for pts in per.values():
        for k, a, b in shift_runs([p[2] for p in pts], int(MIN_SHIFT_S / ssrr.HOP)):
            out.append((pts[a][0], pts[b][0], pts[a][1], pts[b][1], k))
    return out


def shift_runs(ks, min_run):
    """Runs [(value, first index, last index)] of a sequence, each run shorter than min_run absorbed by its longer
    neighbour, so a transposition that flickers for a moment does not cut a repeat."""
    runs = []
    for n, k in enumerate(ks):
        if runs and runs[-1][0] == k:
            runs[-1][2] = n
        else:
            runs.append([k, n, n])
    while len(runs) > 1:
        q = min(range(len(runs)), key=lambda x: runs[x][2] - runs[x][1])
        if runs[q][2] - runs[q][1] + 1 >= min_run:
            break
        nb = 1 if q == 0 else q - 1 if q == len(runs) - 1 else max(q - 1, q + 1, key=lambda x: runs[x][2] - runs[x][1])
        runs[nb][1], runs[nb][2] = min(runs[nb][1], runs[q][1]), max(runs[nb][2], runs[q][2])
        del runs[q]
        merged = [runs[0]]
        for r in runs[1:]:
            if r[0] == merged[-1][0]:
                merged[-1][2] = r[2]
            else:
                merged.append(r)
        runs = merged
    return [tuple(r) for r in runs]


def runs(mask):
    """[start, end) of the runs of True in a bool array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def find_sections(R, St, L, E=None, K=None, gap=ssrr.RETURN_GAP_S):
    """Sections of a piece from its repeat matrix R, its static pairs St, and optionally its line contrast E and
    transpositions K: [(start, end, kind, [[a, b, transposition, gap], ...])] in frames, end exclusive; the entries
    are the earlier passages of a Return or Restatement, gap the music between the end of the earlier passage and
    the start of the repeat along that line (lag - line length; negative where the two overlap, as in a figure
    repeated back to back). Where near-duplicate earlier passages merge into one, its gap is the smallest of
    theirs."""
    T = len(R)
    _, lags, fwd, bwd = ssrr.line_chains(R)
    long, ret, _ = ssrr.line_kinds(lags, fwd, bwd, gap)
    static = St.any(1)
    min_chain = int(ssrr.LONG_S / ssrr.HOP)
    lines = sorted(repeat_lines(R, min_chain, E, K))
    joined = []                                 # one repeat broken by a dropout, at about the same lag
    for f0, f1, g0, g1, k in lines:
        for j in joined:
            if j[4] == k and 0 <= f0 - j[1] <= L and abs(g0 - j[3]) <= JOIN_LAG_S / ssrr.HOP:
                j[1], j[3] = max(j[1], f1), g1
                break
        else:
            joined.append([f0, f1, g0, g1, k])

    def lag_at(ln, f):                          # the lag drifts along a line when the tempo differs
        f0, f1, g0, g1 = ln[:4]
        return g0 if f1 == f0 else g0 + (g1 - g0) * (f - f0) / (f1 - f0)

    # A repeat section starts wherever a repeat starts (starts closer than SECTION_START_S are one), and names the
    # earlier passages of the repeats under way at its start, each over the part of the section it covers: so an
    # earlier passage always lies before its section, even when one repeat begins while another is still going on.
    near = int(SECTION_START_S / ssrr.HOP)
    cover = np.zeros(T, bool)
    for ln in joined:
        cover[ln[0]:ln[1] + 1] = True
    spans = []                                  # [start, end, earlier passages]
    for A, B in runs(cover):
        inside = [ln for ln in joined if A <= ln[0] < B]
        points = []
        for f0 in sorted(ln[0] for ln in inside):
            if not points or f0 - points[-1] >= near:
                points.append(f0)
        if len(points) > 1 and B - points[-1] < near:
            points.pop()
        for k, p in enumerate(points):
            q = points[k + 1] if k + 1 < len(points) else B
            src = []
            for ln in inside:
                if ln[0] < min(p + near, q) and ln[1] >= p:
                    a, b = max(ln[0], p), min(ln[1] + 1, q)
                    src.append([max(int(round(a - lag_at(ln, a))), 0), int(round(b - 1 - lag_at(ln, b - 1))) + 1,
                                ln[4], int(round(ln[3] - (ln[1] - ln[0] + 1)))])
            spans.append([int(p), int(q), src])
    for s in spans:                             # drop near-duplicate earlier passages (more than half shared)
        kept = []
        for a, b, k, g in sorted(s[2]):
            if kept and min(b, kept[-1][1]) - a > 0.5 * min(b - a, kept[-1][1] - kept[-1][0]):
                # the nearer line's gap, as a frame on any line nearer than --gap restates: for lines from one
                # repeat start, the start minus the end of the merged passage (the farther one's would overstate it)
                kept[-1][1], kept[-1][3] = max(kept[-1][1], b), min(kept[-1][3], g)
            else:
                kept.append([a, b, k, g])
        # a scrap of a repeat that ends just after the section starts is not named beside longer passages
        s[2] = [x for x in kept if x[1] - x[0] >= MIN_SOURCE_S / ssrr.HOP] or kept
    label = np.zeros(T, np.int8)                # 0 other, 1 repeat, 2 static
    for a, b in runs(static):
        if b - a >= MIN_STATIC_S / ssrr.HOP:
            first = np.nonzero(St[a])[0]        # the frames the block's first frame matches, >= one path back
            label[max(int(first.min()), a - L):b] = 2
    for a, b, _ in spans:
        label[a:b] = 1
    out = []
    for kind, code in (("Static", 2), ("Other", 0)):
        for a, b in runs(label == code):
            if kind == "Static" and b - a < MIN_STATIC_S / ssrr.HOP:
                kind_ab = "Other"               # cut short by a repeat
            else:
                kind_ab = kind
            out.append([int(a), int(b), kind_ab, []])
    for a, b, src in spans:                     # Return when most of its frames return, frame by frame
        kind = "Return" if ret[a:b].sum() > (long[a:b] & ~ret[a:b]).sum() else "Restatement"
        out.append([int(a), int(b), kind, [[int(x), int(y), int(k), int(g)] for x, y, k, g in src]])
    out.sort()
    merged = []
    for s in out:
        if merged and s[2] in ("Other", "Static") and merged[-1][2] == s[2]:
            merged[-1][1] = s[1]                # also two static blocks that a short Other below had joined
        elif merged and s[2] == "Other" and s[1] - s[0] < MIN_OTHER_S / ssrr.HOP:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return merged


def mmss(frames):
    s = int(round(frames * ssrr.HOP))
    return f"{s // 60}:{s % 60:02d}"


def marker_text(kind, src):
    if kind not in ("Return", "Restatement"):
        return PREFIX + kind
    named = ", ".join(f"{mmss(e[0])}-{mmss(e[1])}" + (f" ({e[2]:+d})" if e[2] else "") for e in src[:MAX_LISTED])
    return f"{PREFIX}{kind} of {named}" + (f" (+{len(src) - MAX_LISTED} more)" if len(src) > MAX_LISTED else "")


def analyze(path, paths, name="phrase", gap=ssrr.RETURN_GAP_S):
    """(phrase stats, the same with static blocks included, sections, seconds) of one MIDI file. The sections
    come from the matches with static blocks included."""
    notes = ssrr.midi_notes(path)
    if not notes:
        return None, None, [], 0.0
    t_end = max(n[0] for n in notes) + 1.0
    live, mats, block = ssrr.path_matrices(notes, t_end, paths, shift=(name,))
    L, tau, tau_s = paths[name]
    E, Es, raw, K = mats[name]
    del mats
    st, _, _ = ssrr.repetition_stats(E, Es, raw, live, L, tau, tau_s, exclude_static=True, block=block, gap=gap)
    st0, (_, En, R0, St), _ = ssrr.repetition_stats(E, Es, raw, live, L, tau, tau_s, gap=gap)
    del E, Es, raw, block
    return st, st0, find_sections(R0, St, L, En, K.numpy(), gap), t_end


def seconds_to_tick(mid):
    """A function from seconds to absolute ticks under the file's tempo map."""
    changes = []
    for tr in mid.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "set_tempo":
                changes.append((t, msg.tempo))
    changes.sort(key=lambda c: c[0])            # stable: at one tick, the last tempo in file order wins

    def tick(s):
        at, sec, tempo = 0, 0.0, 500000
        for t, tp in changes:
            dt = mido.tick2second(t - at, mid.ticks_per_beat, tempo)
            if sec + dt > s:
                break
            at, sec, tempo = t, sec + dt, tp
        return at + int(round(mido.second2tick(s - sec, mid.ticks_per_beat, tempo)))
    return tick


def write_markers(src, dst, marks, text):
    """Copy src to dst with a text event at 0 and the markers [(seconds, text)] added to the first track. No marker
    goes past the file's last event, so the file keeps its length. If src was marked by this script already, its
    SSRR text and markers are replaced rather than doubled; all other markers are kept."""
    mid = mido.MidiFile(src)
    tick = seconds_to_tick(mid)
    last = max(sum(msg.time for msg in tr) for tr in mid.tracks)
    t, events, end = 0, [], 0
    for msg in mid.tracks[0]:
        t += msg.time
        if msg.type == "end_of_track":
            end = t
        elif (msg.type == "text" and msg.text.startswith(OWN_TEXT)
              or msg.type == "marker" and OWN_MARKER.fullmatch(msg.text)):
            continue
        else:
            events.append((t, msg))
    added = [(0, mido.MetaMessage("text", text=text))]
    added += [(min(tick(s), last), mido.MetaMessage("marker", text=m)) for s, m in marks]
    events = sorted(events + added, key=lambda e: e[0])     # stable: the file's own events first at a tick
    track, prev = mido.MidiTrack(), 0
    for t, msg in events:
        track.append(msg.copy(time=t - prev))
        prev = t
    track.append(mido.MetaMessage("end_of_track", time=max(end, prev) - prev))
    mid.tracks[0] = track
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    mid.save(tmp)
    os.replace(tmp, dst)


def inside(path, folder):
    """Whether the real path lies in the real folder, or is the folder."""
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:                          # on different drives (Windows): neither contains the other
        return False


def prune_ledger(table, tid, out, gap=ssrr.RETURN_GAP_S):
    """Keep in the ledger only rows that describe the files as they are marked now. A file holds the markers of
    one run, so rows under other thresholds, rules or --gap say nothing about it: if any row has other thresholds,
    rules or gap, every file is marked again. A row whose file is missing is dropped too. A ledger left with no row is
    removed, so that the run writes it afresh with its own columns."""
    if not os.path.exists(table) or os.path.getsize(table) == 0:
        return
    csv.field_size_limit(2 ** 31 - 1)
    with open(table, newline="") as fh:
        head, *body = list(csv.reader(fh))
    if "midi_filename" not in head or "thresholds" not in head:
        sys.exit(f"{table} was not written by ssrr_markers.py: use another --out")
    i, k = head.index("midi_filename"), head.index("thresholds")
    r_ = head.index("rules") if "rules" in head else None
    g_ = head.index("gap") if "gap" in head else None
    keep = body if r_ is not None and g_ is not None and all(
        r[k] == tid and r[r_] == RULES and np.isclose(float(r[g_]), gap) for r in body) else []
    keep = [r for r in keep if os.path.isfile(os.path.join(out, r[i]))]
    if len(keep) < len(body):
        print(f"{len(body) - len(keep)} files in {table} were marked under other thresholds, rules or --gap, or "
              f"are missing: marking them again", file=sys.stderr)
    if not keep:                                # it lists no file: start afresh, with this version's columns
        os.remove(table)                        # (also a header-only ledger, e.g. left by an older version)
    elif len(keep) < len(body):
        with open(table + ".tmp", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(keep)
        os.replace(table + ".tmp", table)


def _job(job):
    src, rel, out, paths, root, gap = job
    dst = os.path.join(out, rel)
    if inside(os.path.realpath(dst), root):     # e.g. through a link in --out
        raise RuntimeError(f"{dst} lies in the input folder {root}")
    st, st0, secs, t_end = analyze(src, paths, gap=gap)
    marks = [(a * ssrr.HOP, marker_text(kind, s)) for a, b, kind, s in secs]
    text = ("SSRR phrase: no notes" if st is None else
            f"SSRR phrase: repetition {st['cover']:.1%} ({st0['cover']:.1%} with static blocks), "
            f"long {st['long']:.1%} ({st0['long']:.1%}), return {st['return']:.1%} ({st0['return']:.1%}), "
            f"static {st['static']:.1%}")
    write_markers(src, dst, marks, text)
    if ssrr.midi_notes(dst) != ssrr.midi_notes(src):
        raise RuntimeError(f"the notes of {dst} differ from {src}")
    nan = float("nan")
    kinds = [s[2] for s in secs]
    return dict(midi_filename=rel, seconds=t_end,
                phrase_cover=st["cover"] if st else nan, phrase_long=st["long"] if st else nan,
                phrase_return=st["return"] if st else nan, phrase_static=st["static"] if st else nan,
                orig_phrase_cover=st0["cover"] if st else nan, orig_phrase_long=st0["long"] if st else nan,
                orig_phrase_return=st0["return"] if st else nan,
                repeats=kinds.count("Return") + kinds.count("Restatement"), returns=kinds.count("Return"),
                restatements=kinds.count("Restatement"), statics=kinds.count("Static"),
                sections=json.dumps([dict(start=round(a * ssrr.HOP, 2), end=round(min(b * ssrr.HOP, t_end), 2), kind=k,
                                          earlier=[[round(x * ssrr.HOP, 2), round(y * ssrr.HOP, 2), shift,
                                                    round(g * ssrr.HOP, 2)] for x, y, shift, g in s])
                                     for a, b, k, s in secs], separators=(",", ":")),
                gap=gap, thresholds=ssrr.thresholds_id(paths), rules=RULES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="folder of MIDI files (searched recursively), e.g. a MAESTRO root")
    ap.add_argument("--out", required=True, help="output folder, outside the input folder")
    ap.add_argument("--procs", type=int, default=os.cpu_count() // 2 or 1)
    ap.add_argument("--long_procs", type=int, default=None,
                    help="workers for files longer than --long_seconds (memory grows with the square of the duration)")
    ap.add_argument("--long_seconds", type=float, default=1200.0)
    ap.add_argument("--thresholds", default=None, help="JSON from 'ssrr.py calibrate --out'")
    ap.add_argument("--gap", type=float, default=ssrr.RETURN_GAP_S,
                    help="seconds of other music after the earlier passage for a repeat to be a Return rather than a "
                         "Restatement (default %(default)s)")
    args = ap.parse_args()
    root, out = os.path.realpath(os.path.expanduser(args.input)), os.path.realpath(os.path.expanduser(args.out))
    if inside(out, root) or inside(root, out):
        sys.exit("--out must be outside the input folder, and must not contain it")
    paths = ssrr.load_thresholds(args.thresholds)
    files = sorted(os.path.relpath(f, root).replace(os.sep, "/")          # as in MAESTRO's CSV, on Windows too
                   for f in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                   if f.lower().endswith(ssrr.MIDI_EXT))
    if not files:
        sys.exit(f"no MIDI files under {root}")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(root):                  # MAESTRO's CSV / JSON / LICENSE / README: the copy stays a dataset
        if os.path.isfile(os.path.join(root, f)) and not f.lower().endswith(ssrr.MIDI_EXT) and f != LEDGER:
            shutil.copy2(os.path.join(root, f), os.path.join(out, f))
    ends = {}
    meta = os.path.join(root, "maestro-v3.0.0.csv")
    if os.path.exists(meta):
        import pandas as pd
        m = pd.read_csv(meta)
        ends = dict(zip(m.midi_filename, m.duration))
    jobs = [(os.path.join(root, f), f, out, paths, root, args.gap) for f in files]
    tid = ssrr.thresholds_id(paths)
    table = os.path.join(out, LEDGER)
    prune_ledger(table, tid, out, args.gap)
    key = (lambda j: (j["midi_filename"], j.get("thresholds")) if isinstance(j, dict)
           else (j[1], ssrr.thresholds_id(j[3])))
    long_jobs = [j for j in jobs if ends.get(j[1], 0) > args.long_seconds]
    short_jobs = [j for j in jobs if j not in long_jobs]
    ids = ("midi_filename", "sections", "thresholds", "rules")
    if long_jobs:
        ssrr.run_pool(_job, long_jobs, key, table, args.long_procs or args.procs, "long files: ", ids=ids)
    df = ssrr.run_pool(_job, short_jobs, key, table, args.procs, "files: ", ids=ids)
    df = df[(df.thresholds == tid) & df.midi_filename.isin(files)]
    print(f"{len(df)} files marked in {out}: {df.repeats.sum()} repeat sections ({df.returns.sum()} returns, "
          f"{df.restatements.sum()} restatements), {df.statics.sum()} static; phrase repetition "
          f"{df.phrase_cover.mean():.1%}, return {df.phrase_return.mean():.1%} on average")


if __name__ == "__main__":
    main()
