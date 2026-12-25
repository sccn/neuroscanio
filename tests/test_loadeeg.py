"""Neuroscan .EEG unit, real-recording, headless MATLAB, and parity tests."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eeglab_neuroscanio import loadeeg, pop_loadeeg
from eeglab_neuroscanio.pop_loadeeg import _ranges, pop_loadeeg_dialog_spec
from tests.conftest import (
    assert_same_eeg,
    mat_events,
    mat_labels,
    mat_number,
    mat_string_list,
    require_real_recording,
    write_neuroscan_eeg,
)


def _expected_scaled_eeg(first: np.ndarray, second: np.ndarray | None = None) -> np.ndarray:
    raw = first if second is None else np.concatenate([first, second], axis=1)
    factors = np.asarray([2.0 / 204.8, 8.0 / 204.8], dtype=float)
    baselines = np.asarray([100.0, 200.0], dtype=float)
    return (raw.astype(float) - baselines[:, None]) * factors[:, None]


def test_loadeeg_short_and_autodetected_int32(
    run_mode: str,
    shared_eeg_fixtures: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    short_file = Path(shared_eeg_fixtures["short_file"])
    int32_file = Path(shared_eeg_fixtures["int32_file"])
    expected_short = _expected_scaled_eeg(shared_eeg_fixtures["first_short"], shared_eeg_fixtures["second_short"])
    expected_int32 = _expected_scaled_eeg(shared_eeg_fixtures["first_int32"], shared_eeg_fixtures["second_int32"])

    if run_mode == "python":
        for path, expected, kwargs in (
            (short_file, expected_short, {"format": "short"}),
            (int32_file, expected_int32, {}),
        ):
            sig, acc, typ, rts, resp, names, pnts, sweeps, srate, xmin, xmax = loadeeg(path, **kwargs)
            np.testing.assert_allclose(sig, expected, rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(acc, [1, 0])
            np.testing.assert_array_equal(typ, [11, 12])
            np.testing.assert_allclose(rts, [0.125, 0.25], rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(resp, [21, 22])
            assert names == ["Fz", "Cz"]
            assert (pnts, sweeps, srate, xmin, xmax) == (51, 2, 100.0, -0.125, 0.375)
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        for call_args, expected in (
            ((str(short_file), "all", "all", "all", "all", "all", "all", "short"), expected_short),
            ((str(int32_file),), expected_int32),
        ):
            res = runner.call("loadeeg", *call_args)
            np.testing.assert_allclose(res["signal"], expected, rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(res["accept"].ravel(), [1, 0])
            np.testing.assert_array_equal(res["types"].ravel(), [11, 12])
            np.testing.assert_allclose(res["rt"].ravel(), [0.125, 0.25], rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(res["response"].ravel(), [21, 22])
            assert mat_string_list(res["names"]) == ["Fz", "Cz"]
            assert (
                int(mat_number(res["points"])),
                int(mat_number(res["sweeps"])),
                float(mat_number(res["srate"])),
                float(mat_number(res["xmin"])),
                float(mat_number(res["xmax"])),
            ) == (51, 2, 100.0, -0.125, 0.375)
    else:
        runner = request.getfixturevalue("matlab_runner")
        pairs = (
            ("short", loadeeg(short_file, format="short"), runner.call("loadeeg", str(short_file), "all", "all", "all", "all", "all", "all", "short")),
            ("int32-auto", loadeeg(int32_file), runner.call("loadeeg", str(int32_file))),
        )
        for label, py_out, mat_out in pairs:
            sig, acc, typ, rts, resp, names, pnts, sweeps, srate, xmin, xmax = py_out
            np.testing.assert_allclose(sig, mat_out["signal"], rtol=0.0, atol=1e-12, err_msg=label)
            np.testing.assert_array_equal(acc, mat_out["accept"].ravel().astype(int))
            np.testing.assert_array_equal(typ, mat_out["types"].ravel().astype(int))
            np.testing.assert_allclose(rts, mat_out["rt"].ravel(), rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(resp, mat_out["response"].ravel().astype(int))
            assert names == mat_string_list(mat_out["names"])
            assert pnts == int(mat_number(mat_out["points"]))
            assert sweeps == int(mat_number(mat_out["sweeps"]))
            assert srate == pytest.approx(float(mat_number(mat_out["srate"])), rel=0, abs=1e-12)
            assert xmin == pytest.approx(float(mat_number(mat_out["xmin"])), rel=0, abs=1e-12)
            assert xmax == pytest.approx(float(mat_number(mat_out["xmax"])), rel=0, abs=1e-12)


def test_loadeeg_one_based_subset_selection(
    run_mode: str,
    shared_eeg_fixtures: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    short_file = Path(shared_eeg_fixtures["short_file"])
    second = np.asarray(shared_eeg_fixtures["second_short"])
    expected_sig = (second[[1]].astype(float) - 200.0) * (8.0 / 204.8)

    if run_mode == "python":
        sig, acc, typ, rts, resp, names, pnts, sweeps, *_ = loadeeg(
            short_file,
            chanlist=[2],
            triallist=[2],
            typerange=[12],
            accepttype=[0],
            rtrange=[0.25],
            responsetype=[22],
            format="short",
        )
        np.testing.assert_allclose(sig, expected_sig, rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(acc, [0])
        np.testing.assert_array_equal(typ, [12])
        np.testing.assert_allclose(rts, [0.25], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(resp, [22])
        assert names == ["Cz"]
        assert (pnts, sweeps) == (51, 1)
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        res = runner.call("loadeeg", str(short_file), [2], [2], [12], [0], [0.25], [22], "short")
        np.testing.assert_allclose(res["signal"], expected_sig, rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(res["accept"].ravel(), [0])
        np.testing.assert_array_equal(res["types"].ravel(), [12])
        np.testing.assert_allclose(res["rt"].ravel(), [0.25], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(res["response"].ravel(), [22])
        assert mat_string_list(res["names"]) == ["Cz"]
        assert (int(mat_number(res["points"])), int(mat_number(res["sweeps"]))) == (51, 1)
    else:
        runner = request.getfixturevalue("matlab_runner")
        py_out = loadeeg(
            short_file,
            chanlist=[2],
            triallist=[2],
            typerange=[12],
            accepttype=[0],
            rtrange=[0.25],
            responsetype=[22],
            format="short",
        )
        mat_out = runner.call("loadeeg", str(short_file), [2], [2], [12], [0], [0.25], [22], "short")
        np.testing.assert_allclose(py_out[0], mat_out["signal"], rtol=0.0, atol=1e-12)
        assert py_out[5] == mat_string_list(mat_out["names"]) == ["Cz"]


def test_pop_loadeeg_multi_sweep_single_sweep_and_latency_order(
    run_mode: str,
    shared_eeg_fixtures: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    short_file = Path(shared_eeg_fixtures["short_file"])
    int32_file = Path(shared_eeg_fixtures["int32_file"])
    order_file = Path(shared_eeg_fixtures["order_file"])
    short_dir = f"{short_file.parent}{os.sep}"
    int32_dir = f"{int32_file.parent}{os.sep}"
    order_dir = f"{order_file.parent}{os.sep}"

    if run_mode == "python":
        eeg_short, com_short = pop_loadeeg(short_file.name, short_dir, return_com=True)
        assert eeg_short["data"].shape == (2, 51, 2)
        assert (eeg_short["xmin"], eeg_short["xmax"]) == (-0.125, 0.375)
        assert [(e["type"], e["latency"]) for e in eeg_short["event"]] == [
            ("TLE", 13.5),
            ("RT", 26.0),
            ("TLE", 64.5),
            ("RT", 89.5),
        ]
        assert com_short.startswith(f"EEG = pop_loadeeg('{short_file.name}', '{short_dir}'")

        eeg_single = pop_loadeeg(short_file.name, short_dir, [2], [2], [12], [22], "short")
        assert eeg_single["data"].shape == (1, 51)
        assert (eeg_single["trials"], eeg_single["xmin"], eeg_single["xmax"]) == (1, 0.0, 0.5)
        assert [(e["type"], e["latency"]) for e in eeg_single["event"]] == [("TLE", 1.0), ("RT", 26.0)]

        eeg_order, com_order = pop_loadeeg(order_file.name, order_dir, [], [1, 2], [], [], return_com=True)
        latencies = [float(e["latency"]) for e in eeg_order["event"]]
        assert latencies == sorted(latencies) == [7.25, 13.5, 64.5, 89.5]
        assert [e["type"] for e in eeg_order["event"]] == ["RT", "TLE", "TLE", "RT"]
        assert "'triallist'" not in com_order and "'chanlist'" not in com_order
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        mat_short = runner.call("pop_loadeeg", short_file.name, short_dir)
        assert mat_short["data"].shape == (2, 51, 2)
        assert mat_events(mat_short["event"]) == [("TLE", 13.5), ("RT", 26.0), ("TLE", 64.5), ("RT", 89.5)]

        mat_single = runner.call("pop_loadeeg", short_file.name, short_dir, [2], [2], [12], [22], "short")
        assert mat_single["data"].shape == (1, 51)
        assert (int(mat_number(mat_single["trials"])), float(mat_number(mat_single["xmin"])), float(mat_number(mat_single["xmax"]))) == (1, 0.0, 0.5)
        assert mat_events(mat_single["event"]) == [("TLE", 1.0), ("RT", 26.0)]

        mat_order = runner.call("pop_loadeeg", order_file.name, order_dir, [], [1, 2], [], [])
        assert mat_events(mat_order["event"]) == [("RT", 7.25), ("TLE", 13.5), ("TLE", 64.5), ("RT", 89.5)]
    else:
        runner = request.getfixturevalue("matlab_runner")
        assert_same_eeg(
            pop_loadeeg(short_file.name, short_dir),
            runner.call("pop_loadeeg", short_file.name, short_dir),
            label="pop_loadeeg short 2 sweeps",
        )
        assert_same_eeg(
            pop_loadeeg(int32_file.name, int32_dir),
            runner.call("pop_loadeeg", int32_file.name, int32_dir),
            label="pop_loadeeg int32 auto 2 sweeps",
        )
        assert_same_eeg(
            pop_loadeeg(short_file.name, short_dir, [2], [2], [12], [22], "short"),
            runner.call("pop_loadeeg", short_file.name, short_dir, [2], [2], [12], [22], "short"),
            label="pop_loadeeg single sweep xmin=0",
        )
        assert_same_eeg(
            pop_loadeeg(order_file.name, order_dir, [], [1, 2], [], []),
            runner.call("pop_loadeeg", order_file.name, order_dir, [], [1, 2], [], []),
            label="pop_loadeeg pre-TLE RT latency ordering",
        )


def test_eeglab_suite_testeeg_recording(
    run_mode: str,
    eeglab_suite_root: Path | None,
    request: pytest.FixtureRequest,
) -> None:
    if eeglab_suite_root is None:
        pytest.skip("eeglab_testcases Neuroscan recordings are not configured")

    testeeg = require_real_recording(eeglab_suite_root / "unittesting_binary/testfiles/neuroscan/TESTEEG.EEG")
    folder = f"{testeeg.parent}{os.sep}"

    if run_mode == "python":
        sig, acc, typ, _rts, _resp, names, pnts, sweeps, srate, *_ = loadeeg(
            testeeg, chanlist=[1, 2, 3, 4], triallist=[1, 2, 3]
        )
        assert sig.shape == (4, 2100)
        assert (pnts, sweeps, srate) == (700, 3, 1000.0)
        assert names == ["FP1", "FP2", "F3", "F4"]
        np.testing.assert_array_equal(acc, [1, 1, 1])
        np.testing.assert_array_equal(typ, [10001, 8002, 9003])

        eeg = pop_loadeeg(testeeg.name, folder, [1, 2, 3, 4], [1, 2, 3])
        assert eeg["data"].shape == (4, 700, 3)
        assert [c["labels"] for c in eeg["chanlocs"]] == ["FP1", "FP2", "F3", "F4"]
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        mat_low = runner.call("loadeeg", str(testeeg), [1, 2, 3, 4], [1, 2, 3])
        assert mat_low["signal"].shape == (4, 2100)
        assert mat_string_list(mat_low["names"]) == ["FP1", "FP2", "F3", "F4"]

        mat_eeg = runner.call("pop_loadeeg", testeeg.name, folder, [1, 2, 3, 4], [1, 2, 3])
        assert mat_eeg["data"].shape == (4, 700, 3)
        assert mat_labels(mat_eeg["chanlocs"]) == ["FP1", "FP2", "F3", "F4"]
    else:
        runner = request.getfixturevalue("matlab_runner")
        py_low = loadeeg(testeeg, chanlist=[1, 2, 3, 4], triallist=[1, 2, 3])
        mat_low = runner.call("loadeeg", str(testeeg), [1, 2, 3, 4], [1, 2, 3])
        np.testing.assert_allclose(py_low[0], mat_low["signal"], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(py_low[1], mat_low["accept"].ravel().astype(int))
        np.testing.assert_array_equal(py_low[2], mat_low["types"].ravel().astype(int))
        np.testing.assert_allclose(py_low[3], mat_low["rt"].ravel(), rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(py_low[4], mat_low["response"].ravel().astype(int))
        assert py_low[5] == mat_string_list(mat_low["names"])

        py_eeg = pop_loadeeg(testeeg.name, folder, [1, 2, 3, 4], [1, 2, 3])
        mat_eeg = runner.call("pop_loadeeg", testeeg.name, folder, [1, 2, 3, 4], [1, 2, 3])
        assert_same_eeg(py_eeg, mat_eeg, label="TESTEEG.EEG subset pop_loadeeg")


def test_loadeeg_discards_incomplete_truncated_sweep(
    python_only: None,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = tmp_path / "bugzilla_456.eeg"
    first, _second = write_neuroscan_eeg(
        source,
        dtype="short",
        truncate_second=True,
        points=3,
        srate=250,
        xmin=-0.1,
        xmax=0.1,
        rts=(350.0, 450.0),
    )
    with caplog.at_level(logging.WARNING, logger="eeglab_neuroscanio.loadeeg"):
        result = loadeeg(source, format="short")
    signal, accept, types, reaction_times, responses, names, points, sweeps, srate, xmin, xmax = result
    expected = _expected_scaled_eeg(first)
    np.testing.assert_allclose(signal, expected)
    np.testing.assert_array_equal(accept, [1])
    np.testing.assert_array_equal(types, [11])
    np.testing.assert_allclose(reaction_times, [350.0])
    np.testing.assert_array_equal(responses, [21])
    assert names == ["Fz", "Cz"]
    assert (points, sweeps, srate) == (3, 1, 250)
    assert xmin == pytest.approx(-0.1)
    assert xmax == pytest.approx(0.1)
    assert "incomplete data were discarded" in caplog.text


def test_loadeeg_two_element_rtrange_interval(python_only: None, tmp_path: Path) -> None:
    source = tmp_path / "interval_rt.eeg"
    _first, second = write_neuroscan_eeg(source, dtype="short", points=3, srate=250, rts=(350.0, 450.0))
    signal, accept, types, reaction_times, responses, names, _points, sweeps, *_ = loadeeg(
        source,
        chanlist=[2],
        triallist=[2],
        typerange=[12],
        accepttype=[0],
        rtrange=[400, 500],
        responsetype=[22],
        format="short",
    )
    np.testing.assert_allclose(signal, (second[[1]] - 200) * (8.0 / 204.8))
    np.testing.assert_array_equal(accept, [0])
    np.testing.assert_array_equal(types, [12])
    np.testing.assert_allclose(reaction_times, [450.0])
    np.testing.assert_array_equal(responses, [22])
    assert names == ["Cz"]
    assert sweeps == 1


@pytest.mark.parametrize("precision, expected", [("16", "short"), ("32", "int32"), ("Auto", None), ("0", None)])
def test_pop_loadeeg_parses_subset_text_and_dialog_spec(
    python_only: None,
    precision: str,
    expected: str | None,
) -> None:
    ranges = _ranges({"precision": precision, "trials": "1:3", "types": "1 2", "channels": "", "responses": ""})
    assert ranges.get("format") == expected
    assert ranges["triallist"] == [1, 2, 3]
    assert ranges["typerange"] == [1, 2]

    with pytest.raises(ValueError, match="Auto, 16 or 32"):
        _ranges({"precision": "24"})

    spec = pop_loadeeg_dialog_spec()
    assert spec.function_name == "pop_loadeeg"
    assert [ctrl.tag for ctrl in spec.controls if ctrl.tag] == ["precision", "trials", "types", "channels", "responses"]
