"""Sanity checks of SSRR on synthetic pieces. Run with ``python -m pytest tests`` or ``python tests/test_ssrr.py``.

With SSRR_TEST_INSTALLED=1 they test the installed package instead of this checkout: ssrr is imported from where it
is installed, and the commands ssrr, ssrr-reference, ssrr-plot and ssrr-markers are run. Run them from outside the
checkout:
``cd /tmp && SSRR_TEST_INSTALLED=1 python -m pytest /path/to/SSRR/tests``."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(HERE)
INSTALLED = os.environ.get("SSRR_TEST_INSTALLED") == "1"
if not INSTALLED:
    sys.path.insert(0, ROOT)
import ssrr  # noqa: E402

if INSTALLED and os.path.dirname(os.path.realpath(ssrr.__file__)) == ROOT:
    raise ImportError(f"SSRR_TEST_INSTALLED=1, but ssrr was imported from the checkout ({ssrr.__file__}): "
                      "run the tests from outside it")


def command(script):
    """How to run a script: ``python <checkout>/<script>.py``, or the installed command (ssrr_plot: ssrr-plot)."""
    if not INSTALLED:
        return [sys.executable, os.path.join(ROOT, f"{script}.py")]
    name = script.replace("_", "-")
    exe = shutil.which(name, path=os.pathsep.join([os.path.dirname(sys.executable), os.environ.get("PATH", "")]))
    assert exe, f"the command {name} is not installed"
    return [exe]


def passage(rng, seconds, t0=0.0):
    """Random chords of 1-3 notes every 0.12-0.35 s: material that does not repeat itself."""
    out, t = [], 0.0
    while t < seconds:
        for p in rng.choice(np.arange(36, 97), rng.integers(1, 4), replace=False):
            out.append((t0 + t, int(p), int(rng.integers(40, 100))))
        t += float(rng.uniform(0.12, 0.35))
    return out


def shifted(notes, dt):
    return [(t + dt, p, v) for t, p, v in notes]


def transposed(notes, dt, k, t0=0.0, t1=float("inf")):
    """The notes from t0 to t1, dt later and k semitones higher."""
    return [(t + dt, p + k, v) for t, p, v in notes if t0 <= t < t1]


A = passage(np.random.default_rng(0), 40)
B = passage(np.random.default_rng(1), 40, 40)


def test_unrelated_material_does_not_repeat():
    s = ssrr.score_notes(sorted(A + B))
    assert s["phrase_cover"] < 0.02 and s["motif_cover"] < 0.02 and s["phrase_static"] < 0.05


def test_exact_repeat_covers_the_second_half():
    s = ssrr.score_notes(A + shifted(A, 40))
    # the second 40 s repeat the first: about half of the frames, 40 s back (far), in one 40 s line (long)
    assert 0.45 < s["phrase_cover"] <= 0.55
    assert s["phrase_far"] > 0.45 and s["phrase_long"] > 0.45 and s["phrase_static"] == 0


def test_transposed_slower_varied_repeat_is_found():
    rng = np.random.default_rng(2)
    var = [(40 + 1.1 * t + rng.normal(0, 0.01), p + 3, int(np.clip(v + rng.integers(-15, 15), 1, 127))) for t, p, v in A]
    s = ssrr.score_notes(sorted(A + var))
    assert s["phrase_cover"] > 0.45


def test_return_after_other_material():
    s = ssrr.score_notes(A + B + shifted(A, 80))
    assert 0.3 < s["phrase_cover"] < 0.36 and s["phrase_far"] > 0.3


def test_long_splits_into_return_and_restatement():
    a10 = [n for n in A if n[0] < 10]
    cases = {"aba": A + B + shifted(A, 80), "aa": A + shifted(A, 40),
             "loop": [n for k in range(4) for n in shifted(a10, 10 * k)],       # A A A A, 10 s each
             "abaa": A + B + shifted(A, 80) + shifted(A, 120)}
    s = {k: ssrr.score_notes(v) for k, v in cases.items()}
    for k, x in s.items():
        for p in ssrr.PATHS:
            for pre in ("", "orig_"):
                assert abs(x[f"{pre}{p}_long"] - x[f"{pre}{p}_return"] - x[f"{pre}{p}_restate"]) < 1e-12, (k, p)
    assert s["aba"]["phrase_return"] > 0.3 and s["aba"]["phrase_restate"] == 0, s["aba"]
    assert s["aa"]["phrase_restate"] > 0.45 and s["aa"]["phrase_return"] == 0, s["aa"]
    # the last A lies 20 s past the first, but what lies between is A itself: a restatement, not a return
    assert s["loop"]["phrase_restate"] > 0.7 and s["loop"]["phrase_return"] == 0, s["loop"]
    # the third 40 s returns after B; the fourth restates the third straight away
    assert 0.2 < s["abaa"]["phrase_return"] < 0.27 and 0.2 < s["abaa"]["phrase_restate"] < 0.3, s["abaa"]


def test_gap_sets_what_counts_as_a_return():
    notes = A + B + shifted(A, 80)                  # 40 s of B between A and its return
    near, far = ssrr.score_notes(notes, gap=30.0), ssrr.score_notes(notes, gap=50.0)
    assert near["phrase_return"] > 0.3 and near["phrase_restate"] == 0, near
    assert far["phrase_return"] == 0 and far["phrase_restate"] > 0.3, far
    assert {k: v for k, v in near.items() if "return" not in k and "restate" not in k} == \
           {k: v for k, v in far.items() if "return" not in k and "restate" not in k}


def test_prompt_return_counts_returns_to_material_before_start():
    s = ssrr.score_notes(A + B + shifted(A, 80), start=40.0)                       # A is the prompt
    # all of the return but its edge, where the line runs a frame or two past the repeat and its source into B
    assert s["phrase_return"] > 0.4 and 0 <= s["phrase_return"] - s["phrase_prompt_return"] < 0.02, s
    C = passage(np.random.default_rng(3), 20)
    s = ssrr.score_notes(C + shifted(A + B + shifted(A, 80), 20), start=20.0)    # the prompt is C, A comes after it
    # at most the edge, where the line starts a frame or two early and its source reaches back into C
    assert s["phrase_return"] > 0.25 and s["phrase_prompt_return"] < 0.02, s
    assert ssrr.score_notes(A + B + shifted(A, 80))["phrase_prompt_return"] == 0  # nothing before start 0


def test_held_texture_is_static_not_repeat():
    s = ssrr.score_notes([(k * 0.25, p, 70) for k in range(240) for p in (60, 64, 67)])
    assert s["phrase_static"] > 0.8 and s["phrase_cover"] == 0 and s["orig_phrase_cover"] == 0


def test_ostinato_counts_only_with_static_blocks_included():
    fig = [(0.0, 60), (0.2, 64), (0.4, 67), (0.6, 72), (0.8, 67)]
    s = ssrr.score_notes([(k + t, p, 70) for k in range(60) for t, p in fig])
    assert s["orig_phrase_cover"] > 0.7 and s["phrase_cover"] < s["orig_phrase_cover"] - 0.4
    assert s["phrase_static"] > 0.8


def test_transposition_of_each_match():
    X, _ = ssrr.features(A + transposed(A, 40, 3), t_end=81.0)
    L = ssrr.PATHS["phrase"][0]
    plain = ssrr.enhanced_ssm(X, X, L)
    *same, best = ssrr.enhanced_ssm(X, X, L, shift=True)
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(plain, same))      # the scores do not change
    best = best.numpy()
    assert np.mean([best[f, f - 160] == 3 for f in range(170, 315)]) > 0.9       # 3 semitones higher, 40 s later


def test_start_scores_only_the_continuation():
    s = ssrr.score_notes(A + shifted(A, 40), start=40.0)
    assert s["phrase_cover"] > 0.9


def test_crop_is_a_cut_scored_over_the_crop_length():
    notes = A + shifted(A, 40)
    a = ssrr.score_notes(notes, crop=60.0)
    b = ssrr.score_notes([n for n in notes if n[0] < 59.0], end=60.0)
    assert a == b and a["seconds"] == 60.0


def test_empty_piece():
    s = ssrr.score_notes([])
    assert s["notes"] == 0 and np.isnan(s["phrase_cover"])


def test_silent_share_does_not_depend_on_note_order():
    notes = [(0.0, 60, 70), (1.0, 62, 70), (7.0, 64, 70), (8.0, 65, 70), (14.0, 67, 70), (15.0, 69, 70)]
    a, b = ssrr.score_notes(notes), ssrr.score_notes(notes[::-1])
    assert a["silent_share"] == b["silent_share"] == 12.0 / 16.0
    assert all(a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])) for k in a)


def write_midi(path, notes):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(velocity=v, pitch=p, start=t, end=t + 0.2) for t, p, v in notes]
    pm.instruments.append(inst)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pm.write(path)


def score_cmd(d, out, *extra):
    """Write repeat.mid and random.mid under d/midi; the command that scores them as group demo into out."""
    for name, notes in [("repeat.mid", A + shifted(A, 40)), ("random.mid", sorted(A + B))]:
        write_midi(os.path.join(d, "midi", name), notes)
    return [*command("ssrr"), "score", f"demo={d}/midi", "--out", out, "--procs", "2", *extra]


def strict_thresholds(d):
    """A thresholds JSON under which nothing repeats."""
    import json
    path = os.path.join(d, "strict.json")
    with open(path, "w") as f:
        json.dump({k: dict(frames=L, tau=2.0, tau_static=ts) for k, (L, _, ts) in ssrr.PATHS.items()}, f)
    return path


def test_cli_scores_a_directory_and_resumes():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "scores.csv")
        cmd = score_cmd(d, out)
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "| demo | 2 |" in r.stdout
        import pandas as pd
        rep = pd.read_csv(out).set_index("file").loc[os.path.join(d, "midi", "repeat.mid")]
        assert rep.group == "demo" and 0.45 < rep.phrase_cover <= 0.55
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)       # second run: nothing to score
        assert "0 to score" in r.stderr and len(pd.read_csv(out)) == 2, r.stderr


def test_cli_rescores_under_other_thresholds():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        out, strict = os.path.join(d, "scores.csv"), strict_thresholds(d)
        cmd = score_cmd(d, out)
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        r = subprocess.run(cmd + ["--thresholds", strict], capture_output=True, text=True, check=True)
        assert "2 to score" in r.stderr and "| demo | 2 | 81 | 0.0% ± 0.0 |" in r.stdout, (r.stdout, r.stderr)
        df = pd.read_csv(out)
        rep = df[df.file.str.endswith("repeat.mid")].set_index("thresholds").phrase_cover
        assert len(df) == 4 and rep[ssrr.thresholds_id(ssrr.load_thresholds(strict))] == 0
        assert 0.45 < rep[ssrr.thresholds_id(ssrr.PATHS)] <= 0.55
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "0 to score" in r.stderr, r.stderr


def test_cli_rescores_under_another_gap():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "scores.csv")
        cmd = score_cmd(d, out)
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        r = subprocess.run(cmd + ["--gap", "50"], capture_output=True, text=True, check=True)
        assert "2 to score" in r.stderr, r.stderr
        df = pd.read_csv(out)
        assert len(df) == 4 and sorted(df.gap.unique()) == [ssrr.RETURN_GAP_S, 50.0]
        rep = df[df.file.str.endswith("repeat.mid")].set_index("gap")
        assert (rep.phrase_long > 0.45).all() and (rep.phrase_return == 0).all()        # A A restates either way
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "0 to score" in r.stderr, r.stderr


def test_cli_keeps_group_labels_that_look_like_numbers():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "scores.csv")
        cmd = score_cmd(d, out)
        cmd[cmd.index(f"demo={d}/midi")] = f"007={d}/midi"
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "| 007 | 2 |" in r.stdout, r.stdout
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "0 to score" in r.stderr and "| 007 | 2 |" in r.stdout, (r.stdout, r.stderr)
        assert len(pd.read_csv(out)) == 2


def test_cli_starts_over_on_an_empty_output():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "scores.csv")
        open(out, "w").close()                  # left by a run that stopped before its first row
        r = subprocess.run(score_cmd(d, out), capture_output=True, text=True)
        assert r.returncode == 0 and "| demo | 2 |" in r.stdout, r.stderr


def test_reference_caches_are_kept_apart_by_reference_folder():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        scores = os.path.join(d, "scores.csv")
        subprocess.run(score_cmd(d, scores), capture_output=True, text=True, check=True)
        # the same file names in two folders: piece.mid repeats itself in one and not in the other, and short.mid is
        # too short for the samples' 80 s bin in one and long enough in the other
        write_midi(os.path.join(d, "ref1", "piece.mid"), A + shifted(A, 40))
        write_midi(os.path.join(d, "ref1", "short.mid"), A)
        write_midi(os.path.join(d, "ref2", "piece.mid"), sorted(A + B))
        write_midi(os.path.join(d, "ref2", "short.mid"), sorted(A + B))

        def reference(ref, out):
            subprocess.run([*command("ssrr_reference"), scores, "--reference",
                            os.path.join(d, ref), "--out", os.path.join(d, out), "--min_seconds", "0", "--min_real",
                            "1", "--real_pieces", "2", "--procs", "2"], capture_output=True, text=True, check=True)
            return pd.read_csv(os.path.join(d, out, "per_sample.csv"))[["n_real", "phrase_cover_real"]]

        first = reference("ref1", "out")
        assert (first.n_real == 1).all() and (first.phrase_cover_real > 0.3).all()
        reused, fresh = reference("ref2", "out"), reference("ref2", "fresh")
        assert reused.equals(fresh) and (fresh.n_real == 2).all() and (fresh.phrase_cover_real < 0.05).all()


def test_reference_with_no_bin_of_enough_real_excerpts():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        scores, ref = os.path.join(d, "scores.csv"), os.path.join(d, "reference")
        cmd = score_cmd(d, scores)
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        subprocess.run(cmd + ["--thresholds", strict_thresholds(d)], capture_output=True, text=True, check=True)
        write_midi(os.path.join(d, "real", "one.mid"), sorted(A + B))      # one performance < --min_real 20
        r = subprocess.run([*command("ssrr_reference"), scores, "--reference",
                            os.path.join(d, "real"), "--out", ref, "--min_seconds", "0", "--procs", "2"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        summ = pd.read_csv(os.path.join(ref, "summary.csv"))
        # only the 2 rows under the default thresholds, both without a reference
        assert summ.samples.tolist() == [2] and summ.no_real.tolist() == [2]
        assert len(pd.read_csv(os.path.join(ref, "per_sample.csv"))) == 2


def test_reference_uses_the_scores_gap():
    with tempfile.TemporaryDirectory() as d:
        scores = os.path.join(d, "scores.csv")
        subprocess.run(score_cmd(d, scores), capture_output=True, text=True, check=True)
        write_midi(os.path.join(d, "real", "one.mid"), sorted(A + B))
        r = subprocess.run([*command("ssrr_reference"), scores, "--reference", os.path.join(d, "real"), "--out",
                            os.path.join(d, "ref"), "--min_seconds", "0", "--gap", "50", "--procs", "1"],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "--gap 50" in r.stderr, r.stderr


def test_plot_draws_one_panel_per_file():
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.mid"), os.path.join(d, "b.mid")
        write_midi(a, A + shifted(A, 40))
        write_midi(b, sorted(A + B))
        r = subprocess.run([*command("ssrr_plot"), a, b, "--out", os.path.join(d, "ssm")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert all(os.path.getsize(os.path.join(d, f"ssm.{ext}")) > 0 for ext in ("png", "pdf"))
        cover = dict(re.findall(r"^(\S+): .*?phrase cover ([\d.]+)%", r.stdout, re.M))
        assert 45 < float(cover["a.mid"]) <= 55 and float(cover["b.mid"]) < 2, r.stdout


def meta_texts(path):
    """[(seconds, type, text)] of the text and marker events of a MIDI file."""
    import mido
    t, out = 0.0, []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type in ("text", "marker"):
            out.append((t, msg.type, msg.text))
    return out


def test_markers_join_static_blocks_split_by_a_short_gap():
    import ssrr_markers
    T, L = 200, 32
    R, St = np.zeros((T, T), bool), np.zeros((T, T), bool)
    for a, b in ((40, 80), (84, 130)):          # two static blocks 0.75 s apart, each matching the frame before it
        St[a:b, a - 1] = True
    secs = ssrr_markers.find_sections(R, St, L)
    assert [(a, b, k) for a, b, k, _ in secs] == [(0, 39, "Other"), (39, 130, "Static"), (130, 200, "Other")]


def test_markers_cli_marks_a_repeat_and_keeps_the_notes():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "midi"), os.path.join(d, "marked")
        files = {"repeat.mid": A + shifted(A, 40), os.path.join("sub", "random.mid"): sorted(A + B)}
        for f, notes in files.items():
            write_midi(os.path.join(src, f), notes)
        with open(os.path.join(src, "info.csv"), "w") as fh:
            fh.write("midi_filename\nrepeat.mid\n")
        before = {f: open(os.path.join(src, f), "rb").read() for f in files}
        cmd = [*command("ssrr_markers"), src, "--out", out, "--procs", "2"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

        for f in files:
            assert open(os.path.join(src, f), "rb").read() == before[f]        # the input is not changed
            assert ssrr.midi_notes(os.path.join(out, f)) == ssrr.midi_notes(os.path.join(src, f))
        assert open(os.path.join(out, "info.csv")).read() == "midi_filename\nrepeat.mid\n"
        # the second 40 s restate the first: one Restatement section from about 40 s, naming about 0:00-0:40
        rep = meta_texts(os.path.join(out, "repeat.mid"))
        assert rep[0][1] == "text" and re.fullmatch(r"SSRR phrase: repetition [\d.]+% \([\d.]+% with static blocks\), "
                                                    r"long [\d.]+% \([\d.]+%\), return [\d.]+% \([\d.]+%\), "
                                                    r"static [\d.]+%", rep[0][2]), rep
        kinds = [(t, text) for t, typ, text in rep if typ == "marker"]
        assert kinds[0] == (0.0, "SSRR Other") and len(kinds) == 2, kinds
        t, text = kinds[1]
        a, b = re.fullmatch(r"SSRR Restatement of 0:(\d\d)-0:(\d\d)", text).groups()
        assert 38 <= t <= 44 and int(a) <= 4 and int(b) >= 36, kinds
        assert all(text == "SSRR Other" for _, typ, text in meta_texts(os.path.join(out, "sub", "random.mid"))
                   if typ == "marker")
        df = pd.read_csv(os.path.join(out, "sections.csv")).set_index("midi_filename")
        names = [f.replace(os.sep, "/") for f in files]         # sections.csv writes / on Windows too
        assert sorted(df.index) == sorted(names) and df.repeats.to_dict() == {f: int(f == "repeat.mid") for f in names}
        assert df.orig_phrase_long["repeat.mid"] > 0.45 and df.rules.astype(str).tolist() == ["3", "3"]
        assert df.returns["repeat.mid"] == 0 and df.restatements["repeat.mid"] == 1 and (df.gap == 8.0).all()
        (earlier,) = [s["earlier"] for s in json.loads(df.sections["repeat.mid"]) if s["kind"] == "Restatement"]
        # [start, end, transposition, gap]: the restatement follows its earlier passage straight away
        assert len(earlier) == 1 and earlier[0][1] - earlier[0][0] > 36 and earlier[0][2] == 0, earlier
        assert -4 < earlier[0][3] < 4, earlier

        r = subprocess.run(cmd, capture_output=True, text=True, check=True)     # resumes: nothing left to do
        assert "0 to score" in r.stderr, r.stderr
        os.remove(os.path.join(out, "repeat.mid"))                              # a listed file that is gone
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "1 to score" in r.stderr and os.path.exists(os.path.join(out, "repeat.mid")), r.stderr
        r = subprocess.run([*command("ssrr_markers"), src, "--out", os.path.join(src, "marked")],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "outside the input" in r.stderr, r.stderr


def test_markers_follow_a_repeat_through_merging_lag_bands():
    import ssrr_markers
    T, L = 140, 32
    R, St = np.zeros((T, T), bool), np.zeros((T, T), bool)
    for f in range(64, 104):
        R[f, f - 64] = True                     # 40 frames (10 s) at lag 64 ...
    for f, lag in ((80, 60), (81, 60), (82, 60), (81, 62)):
        R[f, f - lag] = True                    # ... with lag 60 beside it for 3 frames, and lag 62 between the two
    secs = [tuple(s) for s in ssrr_markers.find_sections(R, St, L)]
    # 40 frames at lag 64: 24 frames (6 s) of other music between the two, under the 8 s gap
    assert secs == [(0, 64, "Other", []), (64, 104, "Restatement", [[0, 40, 0, 24]]), (104, 140, "Other", [])], secs
    secs = [tuple(s) for s in ssrr_markers.find_sections(R, St, L, gap=5.0)]
    assert secs[1] == (64, 104, "Return", [[0, 40, 0, 24]]), secs


def test_markers_merge_near_duplicate_passages_with_the_nearer_gap():
    import ssrr_markers
    T, L = 140, 32
    R, St = np.zeros((T, T), bool), np.zeros((T, T), bool)
    for f in range(72, 112):
        R[f, f - 64] = True                     # 0:18-0:28 repeats 0:02-0:12 ...
        R[f, f - 72] = True                     # ... and 0:00-0:10
    secs = [tuple(s) for s in ssrr_markers.find_sections(R, St, L)]
    # one passage, 0:00-0:12, which ends 24 frames (6 s) before the repeat starts: not the 32 of the farther line,
    # which would reach the 8 s gap of a return
    assert secs == [(0, 72, "Other", []), (72, 112, "Restatement", [[0, 48, 0, 24]]), (112, 140, "Other", [])], secs


def test_markers_name_no_scrap_beside_a_longer_passage():
    import ssrr_markers
    T, L = 200, 32
    R, St = np.zeros((T, T), bool), np.zeros((T, T), bool)
    for f in range(64, 104):
        R[f, f - 64] = True                     # a repeat of 0:00-0:10 from 0:16 to 0:26 ...
    for f in range(100, 200):
        R[f, f - 60] = True                     # ... and one of 0:10-0:35 from 0:25, 1 s before the first ends
    secs = [tuple(s) for s in ssrr_markers.find_sections(R, St, L)]
    assert secs == [(0, 64, "Other", []), (64, 100, "Restatement", [[0, 36, 0, 24]]),
                    (100, 200, "Restatement", [[40, 140, 0, -40]])], secs


def sections_of(notes):
    import ssrr_markers
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "piece.mid")
        write_midi(path, notes)
        st, _, secs, _ = ssrr_markers.analyze(path, ssrr.PATHS)
    return st, [(a, b, kind, src, ssrr_markers.marker_text(kind, src)) for a, b, kind, src in secs]


def test_markers_name_a_transposed_repeat():
    import ssrr_markers
    _, secs = sections_of(A + transposed(A, 40, 3))
    assert [s[2] for s in secs] == ["Other", "Restatement"], secs
    a, b, _, src, text = secs[1]
    assert abs(a - 160) <= 4 and [e[2] for e in src] == [3], secs
    assert re.fullmatch(r"SSRR Restatement of 0:0\d-0:4\d \(\+3\)", text), text
    text = ssrr_markers.marker_text("Return", [[0, 160, -3, 50], [200, 240, 0, 10]])
    assert text == "SSRR Return of 0:00-0:40 (-3), 0:50-1:00", text


def test_markers_cut_a_repeat_where_its_transposition_changes():
    import ssrr_markers
    # the second 40 s repeat the first, its second half 5 semitones higher: one line of repeats, two sections
    _, secs = sections_of(A + transposed(A, 40, 0, 0, 20) + transposed(A, 40, 5, 20))
    assert [s[2] for s in secs] == ["Other", "Restatement", "Restatement"], secs
    (a1, _, _, src1, _), (a2, _, _, src2, text) = secs[1:]
    assert abs(a1 - 160) <= 4 and abs(a2 - 240) <= 4, secs
    assert [e[2] for e in src1] == [0] and [e[2] for e in src2] == [5], secs
    assert text.startswith("SSRR Restatement of 0:2") and text.endswith(" (+5)"), text
    # a transposition lasting less than MIN_SHIFT_S (32 frames) joins its longer neighbour
    runs = ssrr_markers.shift_runs([0] * 40 + [2] * 3 + [0] * 20 + [4] * 40 + [1] * 10, 32)
    assert runs == [(0, 0, 62), (4, 63, 112)], runs


def test_markers_mark_a_repeat_inside_static_blocks():
    # an arpeggio over four chords of 6 s each, then other material, then the arpeggio again: every chord is a
    # static block, so without them the return has no long repeat; with them, it is one Return section
    chords = [(60, 64, 67), (57, 60, 64), (53, 57, 60), (55, 59, 62)]
    arp = [(6 * c + r + 0.2 * n, p, 70) for c, (x, y, z) in enumerate(chords) for r in range(6)
           for n, p in enumerate((x, y, z, x + 12, z))]
    st, secs = sections_of(arp + passage(np.random.default_rng(5), 20, 24) + shifted(arp, 44))
    assert st["long"] == 0 and st["static"] > 0.3, st
    assert [s[2] for s in secs] == ["Other", "Return"], secs
    a, b, _, src, _ = secs[1]
    assert abs(a - 176) <= 8 and len(src) == 1 and src[0][0] <= 4 and src[0][1] >= 88 and src[0][2] == 0, secs


def test_markers_mark_a_return_after_other_material():
    _, secs = sections_of(A + B + shifted(A, 80))
    assert [s[2] for s in secs] == ["Other", "Return"], secs
    a, b, _, src, text = secs[1]
    # from about 1:20, naming about 0:00-0:40, with about 40 s (160 frames) of B between the two
    assert abs(a - 320) <= 8 and len(src) == 1 and src[0][0] <= 4 and src[0][1] >= 152, secs
    assert abs(src[0][3] - 160) <= 12 and re.fullmatch(r"SSRR Return of 0:0\d-0:[34]\d", text), (src, text)


def test_markers_never_write_into_the_input():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "data", "input")
        write_midi(os.path.join(src, "piece.mid"), A + shifted(A, 40))
        write_midi(os.path.join(src, "input", "piece.mid"), sorted(A + B))      # would be written to src/piece.mid
        files = [os.path.join(src, "piece.mid"), os.path.join(src, "input", "piece.mid")]
        before = [open(f, "rb").read() for f in files]
        r = subprocess.run([*command("ssrr_markers"), src, "--out", os.path.join(d, "data")],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "must not contain it" in r.stderr, r.stderr
        out = os.path.join(d, "out")                # a link in --out that leads into the input
        os.makedirs(out)
        try:
            os.symlink(os.path.join(src, "input"), os.path.join(out, "input"), target_is_directory=True)
            linked = True
        except OSError:                             # Windows, without the right to create links: not tested there
            linked = False
        if linked:
            r = subprocess.run([*command("ssrr_markers"), src, "--out", out, "--procs", "1"],
                               capture_output=True, text=True)
            assert r.returncode != 0 and "lies in the input folder" in r.stderr, r.stderr
        assert [open(f, "rb").read() for f in files] == before


def test_markers_rerun_under_other_thresholds_or_rules_marks_the_files_again():
    import pandas as pd
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "midi"), os.path.join(d, "marked")
        write_midi(os.path.join(src, "repeat.mid"), A + shifted(A, 40))
        cmd = [*command("ssrr_markers"), src, "--out", out, "--procs", "1"]
        strict = ["--thresholds", strict_thresholds(d)]
        for extra, repeats in (([], 1), (strict, 0), ([], 1)):        # thresholds A, B, then A again
            r = subprocess.run(cmd + extra, capture_output=True, text=True, check=True)
            texts = meta_texts(os.path.join(out, "repeat.mid"))
            assert sum(text.startswith("SSRR Restatement of") for _, _, text in texts) == repeats, (extra, texts,
                                                                                                    r.stderr)
        df = pd.read_csv(os.path.join(out, "sections.csv"))
        assert df.thresholds.tolist() == [ssrr.thresholds_id(ssrr.PATHS)]
        old = df.drop(columns="rules")                                                      # the first rules' ledger
        for rows in (old, old.iloc[:0]):                    # with its row, or only its header (no file listed)
            rows.to_csv(os.path.join(out, "sections.csv"), index=False)
            r = subprocess.run(cmd, capture_output=True, text=True)
            assert r.returncode == 0 and "1 to score" in r.stderr, r.stderr
            assert pd.read_csv(os.path.join(out, "sections.csv")).rules.astype(str).tolist() == ["3"]
        r = subprocess.run(cmd + ["--gap", "30"], capture_output=True, text=True, check=True)      # another gap
        assert "1 to score" in r.stderr and pd.read_csv(os.path.join(out, "sections.csv")).gap.tolist() == [30.0]


def add_markers(path, marks):
    """Add markers [(seconds, text)] to the first track of a MIDI file written by pretty_midi (120 bpm)."""
    import mido
    mid = mido.MidiFile(path)
    t, events = 0, []
    for msg in mid.tracks[0]:
        t += msg.time
        events.append((t, msg))
    end = events.pop()                                       # end_of_track
    events += [(int(round(mido.second2tick(s, mid.ticks_per_beat, 500000))), mido.MetaMessage("marker", text=m))
               for s, m in marks]
    events.sort(key=lambda e: e[0])
    events.append((max(end[0], events[-1][0]), end[1]))
    track, prev = mido.MidiTrack(), 0
    for t, msg in events:
        track.append(msg.copy(time=t - prev))
        prev = t
    mid.tracks[0] = track
    mid.save(path)


def test_markers_mark_a_marked_copy_afresh():
    with tempfile.TemporaryDirectory() as d:
        src, out, again = (os.path.join(d, x) for x in ("midi", "marked", "again"))
        write_midi(os.path.join(src, "repeat.mid"), A + shifted(A, 40))
        own = [(5.0, "Static"), (10.0, "Other"), (20.0, "Verse")]      # the file's own markers, two named like ours
        add_markers(os.path.join(src, "repeat.mid"), own)
        subprocess.run([*command("ssrr_markers"), src, "--out", out, "--procs", "1"],
                       capture_output=True, text=True, check=True)
        r = subprocess.run([*command("ssrr_markers"), out, "--out", again, "--procs", "1"],
                           capture_output=True, text=True, check=True)
        assert "1 to score" in r.stderr, r.stderr          # out's sections.csv is not taken over
        first, second = (meta_texts(os.path.join(x, "repeat.mid")) for x in (out, again))
        assert second == first                               # the SSRR text and markers replaced, not doubled
        kept = [(round(t, 3), text) for t, typ, text in second if typ == "marker" and not text.startswith("SSRR ")]
        assert kept == own, second


def test_markers_follow_the_last_of_simultaneous_tempo_changes():
    import mido
    import ssrr_markers
    mid = mido.MidiFile(ticks_per_beat=480)
    mid.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=1000000),
                                      mido.MetaMessage("set_tempo", tempo=500000),     # this one plays
                                      mido.MetaMessage("end_of_track", time=9600)]))
    tick = ssrr_markers.seconds_to_tick(mid)
    assert tick(4.0) == 3840                                 # 8 beats at 0.5 s
    mid.tracks[0].insert(2, mido.MetaMessage("marker", text="x", time=tick(4.0)))
    mid.tracks[0][-1].time -= tick(4.0)
    t = 0.0
    for msg in mid:                                          # where playback puts it
        t += msg.time
        if msg.type == "marker":
            break
    assert abs(t - 4.0) < 1e-9


def test_markers_accept_input_and_output_on_different_drives():
    import ntpath
    import ssrr_markers
    real = ssrr_markers.os.path.commonpath
    ssrr_markers.os.path.commonpath = ntpath.commonpath      # Windows paths, here
    try:
        assert not ssrr_markers.inside("E:\\marked", "D:\\maestro")
        assert ssrr_markers.inside("D:\\maestro\\2004", "D:\\maestro")
    finally:
        ssrr_markers.os.path.commonpath = real


if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    for k, f in tests:
        f()
        print(f"ok  {k}")
    print(f"{len(tests)} passed")
