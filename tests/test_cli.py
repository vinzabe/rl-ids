import contextlib
import io
import json

from rlids.cli import main


def test_cli_evaluate_random():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["evaluate", "--agent", "random", "--steps", "20",
                   "--episodes", "1"])
    assert rc == 0
    out = json.loads(buf.getvalue())
    assert out["agent"] == "random"
    assert out["steps"] >= 1


def test_cli_evaluate_heuristic():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["evaluate", "--agent", "heuristic", "--steps", "50",
                   "--attack-rate", "0.3"])
    assert rc == 0
    out = json.loads(buf.getvalue())
    assert out["agent"] == "heuristic"
    assert "fpr" in out and "recall" in out


def test_cli_evaluate_qlearn():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["evaluate", "--agent", "qlearn", "--steps", "20",
                   "--episodes", "2"])
    assert rc == 0
