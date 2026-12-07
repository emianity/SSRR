"""Sanity checks of SSRR on synthetic pieces. Run with ``python -m pytest tests`` or ``python tests/test_ssrr.py``.

With SSRR_TEST_INSTALLED=1 they test the installed package instead of this checkout: ssrr is imported from where it
is installed, and the commands ssrr, ssrr-reference and ssrr-plot are run. Run them from outside the checkout:
``cd /tmp && SSRR_TEST_INSTALLED=1 python -m pytest /path/to/SSRR/tests``."""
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


def test_held_texture_is_static_not_repeat():
    s = ssrr.score_notes([(k * 0.25, p, 70) for k in range(240) for p in (60, 64, 67)])
    assert s["phrase_static"] > 0.8 and s["phrase_cover"] == 0 and s["orig_phrase_cover"] == 0


def test_ostinato_counts_only_with_static_blocks_included():
    fig = [(0.0, 60), (0.2, 64), (0.4, 67), (0.6, 72), (0.8, 67)]
    s = ssrr.score_notes([(k + t, p, 70) for k in range(60) for t, p in fig])
    assert s["orig_phrase_cover"] > 0.7 and s["phrase_cover"] < s["orig_phrase_cover"] - 0.4
    assert s["phrase_static"] > 0.8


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


if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    for k, f in tests:
        f()
        print(f"ok  {k}")
    print(f"{len(tests)} passed")
