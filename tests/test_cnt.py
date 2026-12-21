"""Neuroscan .CNT unit, real-recording, headless MATLAB, and parity tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eegprep.functions.adminfunc.storage import MemmapData
import numpy as np
import pytest

from eeglab_neuroscanio import loadcnt, pop_loadcnt
from eeglab_neuroscanio.pop_loadcnt import pop_loadcnt_dialog_spec
from tests.conftest import (
    REPO_ROOT,
    assert_cnt_eeg,
    assert_same_cnt,
    assert_same_samples,
    mat_cnt_events,
    mat_events,
    mat_labels,
    mat_mapping,
    mat_number,
    mat_records,
    require_real_recording,
    write_cnt,
)

REPO_TEST_CNT = REPO_ROOT / "data" / "test.cnt"


def test_pop_loadcnt_wrapper_cases(
    run_mode: str,
    shared_cnt_fixtures: dict[str, Any],
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    int16_file = Path(shared_cnt_fixtures["int16_file"])
    int32_file = Path(shared_cnt_fixtures["int32_file"])
    py_fdt = tmp_path / "py_map.fdt"
    py_fdt32 = tmp_path / "py_map32.fdt"
    mat_fdt = Path(shared_cnt_fixtures["matlab_fdt"])
    mat_fdt32 = Path(shared_cnt_fixtures["matlab_fdt32"])

    def run_python() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        c1 = pop_loadcnt(int32_file, dataformat="int32")
        c2 = pop_loadcnt(int32_file, dataformat="int32", t1=0, lddur=301)
        c3 = pop_loadcnt(int32_file, dataformat="int32", t1=0, sample1=0, lddur="301", ldnsamples=1000)
        c4 = pop_loadcnt(int16_file, dataformat="int16")
        c5 = pop_loadcnt(int16_file, dataformat="int16", memmapfile=py_fdt)
        c6 = pop_loadcnt(int16_file, dataformat="int16", t1=0, lddur=227)
        c7 = pop_loadcnt(int16_file, dataformat="int16", t1=0, sample1=0, lddur="227", ldnsamples=1000)
        c8, command = pop_loadcnt(int32_file, keystroke="on", dataformat="int32", return_com=True)
        c_mem32 = pop_loadcnt(int32_file, dataformat="int32", memmapfile=py_fdt32)
        c_aligned16 = pop_loadcnt(int16_file, dataformat="int16", t1=0, lddur=225)

        assert [c1["pnts"], c2["pnts"], c3["pnts"]] == [1200, 301, 1000]
        assert [c4["pnts"], c6["pnts"], c_aligned16["pnts"], c7["pnts"]] == [1200, 227, 225, 1000]
        assert isinstance(c5["data"], MemmapData) and py_fdt.is_file()
        np.testing.assert_array_equal(np.asarray(c5["data"]), c4["data"])
        assert isinstance(c_mem32["data"], MemmapData) and py_fdt32.is_file()
        np.testing.assert_array_equal(np.asarray(c_mem32["data"]), c1["data"])
        assert c1["nbchan"] == c4["nbchan"] == 2
        assert c1["srate"] == c4["srate"] == 1
        assert [channel["labels"] for channel in c1["chanlocs"]] == ["E1", "E2"]
        assert [event["type"] for event in c1["event"]] == ["7", "boundary", "8"]
        assert [event["type"] for event in c8["event"]] == ["7", "keyboard4", "keypad3", "boundary", "8"]
        assert [event["latency"] for event in c8["event"]] == [1, 11, 21, 31, 1101]
        assert [event["urevent"] for event in c8["event"]] == list(range(5))
        assert "'keystroke', 'on'" in command
        assert "'dataformat', 'int32'" in command
        assert c8["history"] == command
        return [c1, c2, c3, c4, c5, c6, c7, c8], c_mem32, c_aligned16

    def run_matlab() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        runner = request.getfixturevalue("matlab_runner")
        s16, s32 = str(int16_file), str(int32_file)
        m1 = runner.call("pop_loadcnt", s32, "dataformat", "int32")
        m2 = runner.call("pop_loadcnt", s32, "dataformat", "int32", "t1", 0.0, "lddur", 301.0)
        m3 = runner.call("pop_loadcnt", s32, "dataformat", "int32", "t1", 0.0, "sample1", 0.0, "lddur", "301", "ldnsamples", 1000.0)
        m4 = runner.call("pop_loadcnt", s16, "dataformat", "int16")
        m5 = runner.call("pop_loadcnt", s16, "dataformat", "int16", "memmapfile", str(mat_fdt))
        m6 = runner.call("pop_loadcnt", s16, "dataformat", "int16", "t1", 0.0, "lddur", 227.0)
        m7 = runner.call("pop_loadcnt", s16, "dataformat", "int16", "t1", 0.0, "sample1", 0.0, "lddur", "227", "ldnsamples", 1000.0)
        m8 = runner.call("pop_loadcnt", s32, "keystroke", "on", "dataformat", "int32")
        m_mem32 = runner.call("pop_loadcnt", s32, "dataformat", "int32", "memmapfile", str(mat_fdt32))
        m_aligned16 = runner.call("pop_loadcnt", s16, "dataformat", "int16", "t1", 0.0, "lddur", 225.0)

        assert [int(mat_number(m["pnts"])) for m in (m1, m2, m3)] == [1200, 301, 1000]
        # loadcnt.m line 561 reads whole 5-sample blocks when ldnsamples (227) is not a multiple of block_samples (5).
        assert [int(mat_number(m["pnts"])) for m in (m4, m6, m_aligned16, m7)] == [1200, 230, 225, 1000]
        assert bool(mat_number(m5["memmapfile_exists"]))
        assert bool(mat_number(m_mem32["memmapfile_exists"]))
        assert int(mat_number(m1["nbchan"])) == int(mat_number(m4["nbchan"])) == 2
        assert mat_labels(m1["chanlocs"]) == ["E1", "E2"]
        assert [str(t) for t, _ in mat_events(m1["event"])] == ["7", "boundary", "8"]
        assert [str(t) for t, _ in mat_events(m8["event"])] == ["7", "keyboard4", "keypad3", "boundary", "8"]
        assert [lat for _, lat in mat_events(m8["event"])] == [1.0, 11.0, 21.0, 31.0, 1101.0]
        return [m1, m2, m3, m4, m5, m6, m7, m8], m_mem32, m_aligned16

    if run_mode == "python":
        run_python()
    elif run_mode == "matlab":
        run_matlab()
    else:
        py_cases, py_mem32, py_aligned16 = run_python()
        mat_cases, mat_mem32, mat_aligned16 = run_matlab()
        for idx, (py_eeg, mat_eeg) in enumerate(zip(py_cases, mat_cases, strict=True), start=1):
            if idx == 5:
                continue
            if idx == 6:
                assert_same_samples(py_eeg["data"], mat_eeg["data"][:, :227], label="synthetic pop_loadcnt case 6 prefix")
                continue
            assert_cnt_eeg(py_eeg, mat_eeg, label=f"synthetic pop_loadcnt case {idx}")
        assert_cnt_eeg(py_aligned16, mat_aligned16, label="synthetic pop_loadcnt block-aligned int16")
        assert_cnt_eeg({**py_mem32, "data": np.asarray(py_mem32["data"])}, mat_mem32, label="synthetic pop_loadcnt memmap32")


def test_loadcnt_scaling_autodetect_and_precision(
    run_mode: str,
    shared_cnt_fixtures: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    int16_file = Path(shared_cnt_fixtures["int16_file"])
    counts16 = np.asarray(shared_cnt_fixtures["counts16"])
    expected_scaled = np.empty_like(counts16, dtype=np.float32)
    expected_scaled[0] = (counts16[0] - 10) * (2.0 * 102.4 / 204.8)
    expected_scaled[1] = (counts16[1] - 20) * (3.0 * 112.4 / 204.8)

    if run_mode == "python":
        unscaled = loadcnt(int16_file, dataformat="int16", scale="off", precision="double")
        scaled = loadcnt(int16_file, dataformat="auto", precision="single")
        np.testing.assert_array_equal(unscaled["data"], counts16)
        np.testing.assert_allclose(scaled["data"], expected_scaled, rtol=1e-6, atol=1e-6)
        assert unscaled["data"].dtype == np.float64
        assert scaled["data"].dtype == np.float32
        assert scaled["dataformat"] == "int16"
        assert scaled["header"]["block_samples"] == 5
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        unscaled = runner.call("loadcnt", str(int16_file), "dataformat", "int16", "scale", "off", "precision", "double")
        scaled = runner.call("loadcnt", str(int16_file), "dataformat", "auto", "precision", "single")
        np.testing.assert_array_equal(unscaled["data"], counts16)
        np.testing.assert_allclose(scaled["data"], expected_scaled, rtol=1e-6, atol=1e-6)
        assert scaled["data"].dtype == np.float32
    else:
        runner = request.getfixturevalue("matlab_runner")
        py_unscaled = loadcnt(int16_file, dataformat="int16", scale="off", precision="double")
        mat_unscaled = runner.call("loadcnt", str(int16_file), "dataformat", "int16", "scale", "off", "precision", "double")
        assert_same_cnt(py_unscaled, mat_unscaled, label="loadcnt unscaled", filter_expected_events_in_range=True)

        py_scaled = loadcnt(int16_file, dataformat="auto", precision="single")
        mat_scaled = runner.call("loadcnt", str(int16_file), "dataformat", "auto", "precision", "single")
        assert_same_cnt(py_scaled, mat_scaled, label="loadcnt scaled", filter_expected_events_in_range=True)


def test_loadcnt_rounds_only_after_calibration(
    run_mode: str,
    shared_cnt_fixtures: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    cal_file = Path(shared_cnt_fixtures["calibration_file"])
    sensitivity = float(shared_cnt_fixtures["calibration_sensitivity"])
    expected = np.float32(38513 * (sensitivity * (1.0 / 204.8)))

    if run_mode == "python":
        py_cnt = loadcnt(cal_file, dataformat="int32", precision="single")
        np.testing.assert_array_equal(py_cnt["data"], np.array([[expected]], dtype=np.float32))
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        mat_cnt = runner.call("loadcnt", str(cal_file), "dataformat", "int32", "precision", "single")
        np.testing.assert_array_equal(mat_cnt["data"], np.array([[expected]], dtype=np.float32))
    else:
        runner = request.getfixturevalue("matlab_runner")
        py_cnt = loadcnt(cal_file, dataformat="int32", precision="single")
        mat_cnt = runner.call("loadcnt", str(cal_file), "dataformat", "int32", "precision", "single")
        assert_same_cnt(py_cnt, mat_cnt, label="calibration single*double rounding")


def test_pop_loadcnt_crops_and_rebases_events_and_type3_offsets(
    run_mode: str,
    shared_cnt_fixtures: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    int32_file = Path(shared_cnt_fixtures["int32_file"])
    type3_file = Path(shared_cnt_fixtures["type3_file"])

    if run_mode == "python":
        cropped = pop_loadcnt(int32_file, dataformat="int32", t1=200, sample1=10, ldnsamples=21, keystroke="on")
        assert cropped["pnts"] == 21
        assert [event["type"] for event in cropped["event"]] == ["keyboard4", "keypad3", "boundary"]
        assert [event["latency"] for event in cropped["event"]] == [1, 11, 21]

        low_t3 = loadcnt(type3_file, dataformat="int32")
        eeg_t3 = pop_loadcnt(type3_file, dataformat="int32")
        assert [event["offset"] for event in low_t3["event"]] == [0, 9]
        assert [event["latency"] for event in eeg_t3["event"]] == [1, 10]
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        cropped = runner.call(
            "pop_loadcnt", str(int32_file), "dataformat", "int32", "t1", 200.0, "sample1", 10.0, "ldnsamples", 21.0, "keystroke", "on"
        )
        assert int(mat_number(cropped["pnts"])) == 21
        assert [str(t) for t, _ in mat_events(cropped["event"])] == ["keyboard4", "keypad3", "boundary"]
        assert [lat for _, lat in mat_events(cropped["event"])] == [1.0, 11.0, 21.0]

        low_t3 = runner.call("loadcnt", str(type3_file), "dataformat", "int32")
        eeg_t3 = runner.call("pop_loadcnt", str(type3_file), "dataformat", "int32")
        assert [off for _, off in mat_cnt_events(low_t3["event"])] == [0.0, 9.0]
        assert [lat for _, lat in mat_events(eeg_t3["event"])] == [1.0, 10.0]
    else:
        runner = request.getfixturevalue("matlab_runner")
        py_cropped = pop_loadcnt(int32_file, dataformat="int32", t1=200, sample1=10, ldnsamples=21, keystroke="on")
        mat_cropped = runner.call(
            "pop_loadcnt", str(int32_file), "dataformat", "int32", "t1", 200.0, "sample1", 10.0, "ldnsamples", 21.0, "keystroke", "on"
        )
        assert_cnt_eeg(py_cropped, mat_cropped, label="cropped pop_loadcnt")

        py_low_t3 = loadcnt(type3_file, dataformat="int32")
        mat_low_t3 = runner.call("loadcnt", str(type3_file), "dataformat", "int32")
        assert_same_cnt(py_low_t3, mat_low_t3, label="type3 loadcnt")

        py_eeg_t3 = pop_loadcnt(type3_file, dataformat="int32")
        mat_eeg_t3 = runner.call("pop_loadcnt", str(type3_file), "dataformat", "int32")
        assert_cnt_eeg(py_eeg_t3, mat_eeg_t3, label="type3 pop_loadcnt")


def test_loadcnt_int32_eof_truncation(
    run_mode: str,
    shared_cnt_fixtures: dict[str, Any],
    request: pytest.FixtureRequest,
) -> None:
    int32_file = Path(shared_cnt_fixtures["int32_file"])
    counts32 = np.asarray(shared_cnt_fixtures["counts32"])

    if run_mode == "python":
        with pytest.warns(RuntimeWarning, match="only 1200 remain; truncating"):
            loaded = loadcnt(int32_file, dataformat="int32", scale="off", sample1=0, ldnsamples=1500)
        np.testing.assert_array_equal(loaded["data"], counts32)
        assert loaded["ldnsamples"] == 1200
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        loaded = runner.call("loadcnt", str(int32_file), "dataformat", "int32", "scale", "off", "sample1", 0.0, "ldnsamples", 1500.0)
        np.testing.assert_array_equal(loaded["data"], counts32)
        assert int(mat_number(loaded["ldnsamples"])) == 1200
    else:
        runner = request.getfixturevalue("matlab_runner")
        with pytest.warns(RuntimeWarning, match="only 1200 remain; truncating"):
            py_loaded = loadcnt(int32_file, dataformat="int32", scale="off", sample1=0, ldnsamples=1500)
        mat_loaded = runner.call("loadcnt", str(int32_file), "dataformat", "int32", "scale", "off", "sample1", 0.0, "ldnsamples", 1500.0)
        assert_same_cnt(py_loaded, mat_loaded, label="int32 EOF truncation", filter_expected_events_in_range=True)


def test_repository_data_test_cnt(
    run_mode: str,
    request: pytest.FixtureRequest,
) -> None:
    recording = require_real_recording(REPO_TEST_CNT)

    if run_mode == "python":
        cnt = loadcnt(recording)
        assert cnt["data"].shape == (34, 270800)
        assert cnt["data"].dtype == np.float32
        assert cnt["header"]["rate"] == 500
        assert cnt["ldnsamples"] == 270800

        eeg = pop_loadcnt(recording)
        assert (eeg["nbchan"], eeg["pnts"], eeg["srate"]) == (34, 270800, 500.0)
        assert len(eeg["event"]) == 320

        eeg_keys = pop_loadcnt(recording, keystroke="on")
        assert len(eeg_keys["event"]) == 359
        assert "keypad2" in {str(e["type"]) for e in eeg_keys["event"]}

        cnt_s = loadcnt(recording, sample1=500, ldnsamples=1000)
        cnt_t = loadcnt(recording, t1=1.0, lddur=2.0)
        np.testing.assert_array_equal(cnt_s["data"], cnt["data"][:, 500:1500])
        np.testing.assert_array_equal(cnt_t["data"], cnt["data"][:, 500:1500])

        eeg_ev_crop = pop_loadcnt(recording, sample1=6000, ldnsamples=3500, keystroke="on")
        assert eeg_ev_crop["pnts"] == 3500
        assert "keypad2" in {str(e["type"]) for e in eeg_ev_crop["event"]}
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        rec_str = str(recording)
        cnt = runner.call("loadcnt", rec_str)
        assert cnt["data"].shape == (34, 270800)
        assert mat_number(mat_mapping(cnt["header"])["rate"]) == 500
        assert int(mat_number(cnt["ldnsamples"])) == 270800

        eeg = runner.call("pop_loadcnt", rec_str)
        assert len(mat_events(eeg["event"])) == 320

        eeg_keys = runner.call("pop_loadcnt", rec_str, "keystroke", "on")
        ev_keys = mat_events(eeg_keys["event"])
        assert len(ev_keys) == 359
        assert "keypad2" in {str(t) for t, _ in ev_keys}

        cnt_s = runner.call("loadcnt", rec_str, "sample1", 500.0, "ldnsamples", 1000.0)
        cnt_t = runner.call("loadcnt", rec_str, "t1", 1.0, "lddur", 2.0)
        np.testing.assert_array_equal(cnt_s["data"], cnt["data"][:, 500:1500])
        np.testing.assert_array_equal(cnt_t["data"], cnt["data"][:, 500:1500])

        eeg_ev_crop = runner.call("pop_loadcnt", rec_str, "sample1", 6000.0, "ldnsamples", 3500.0, "keystroke", "on")
        assert int(mat_number(eeg_ev_crop["pnts"])) == 3500
    else:
        runner = request.getfixturevalue("matlab_runner")
        rec_str = str(recording)

        assert_same_cnt(loadcnt(recording), runner.call("loadcnt", rec_str), label="data/test.cnt loadcnt", filter_expected_events_in_range=True)
        assert_cnt_eeg(pop_loadcnt(recording), runner.call("pop_loadcnt", rec_str), label="data/test.cnt pop_loadcnt")
        assert_cnt_eeg(
            pop_loadcnt(recording, keystroke="on"),
            runner.call("pop_loadcnt", rec_str, "keystroke", "on"),
            label="data/test.cnt pop_loadcnt keystroke",
        )
        assert_same_cnt(
            loadcnt(recording, sample1=500, ldnsamples=1000),
            runner.call("loadcnt", rec_str, "sample1", 500.0, "ldnsamples", 1000.0),
            label="data/test.cnt loadcnt sample1/ldnsamples",
            filter_expected_events_in_range=True,
        )
        # When 100% of events fall outside [500, 1500), EEGLAB eeg_checkset.m line 464 early-returns EEGFINAL
        # before emptying EEG.event; compare signal samples here, and full EEG+events on [6000, 9500) below.
        py_empty_ev = pop_loadcnt(recording, sample1=500, ldnsamples=1000)
        mat_empty_ev = runner.call("pop_loadcnt", rec_str, "sample1", 500.0, "ldnsamples", 1000.0)
        assert len(py_empty_ev["event"]) == 0
        assert_same_samples(py_empty_ev["data"], mat_empty_ev["data"], label="data/test.cnt pop_loadcnt sample1/ldnsamples")

        assert_same_cnt(
            loadcnt(recording, t1=1.0, lddur=2.0),
            runner.call("loadcnt", rec_str, "t1", 1.0, "lddur", 2.0),
            label="data/test.cnt loadcnt t1/lddur",
            filter_expected_events_in_range=True,
        )
        py_t_crop = pop_loadcnt(recording, t1=1.0, lddur=2.0)
        mat_t_crop = runner.call("pop_loadcnt", rec_str, "t1", 1.0, "lddur", 2.0)
        assert_same_samples(py_t_crop["data"], mat_t_crop["data"], label="data/test.cnt pop_loadcnt t1/lddur")

        assert_same_cnt(
            loadcnt(recording, sample1=6000, ldnsamples=3500),
            runner.call("loadcnt", rec_str, "sample1", 6000.0, "ldnsamples", 3500.0),
            label="data/test.cnt loadcnt cropped with events",
            filter_expected_events_in_range=True,
        )
        assert_cnt_eeg(
            pop_loadcnt(recording, t1=12.0, lddur=7.0),
            runner.call("pop_loadcnt", rec_str, "t1", 12.0, "lddur", 7.0),
            label="data/test.cnt pop_loadcnt t1=12/lddur=7",
        )
        assert_cnt_eeg(
            pop_loadcnt(recording, sample1=6000, ldnsamples=3500, keystroke="on"),
            runner.call("pop_loadcnt", rec_str, "sample1", 6000.0, "ldnsamples", 3500.0, "keystroke", "on"),
            label="data/test.cnt pop_loadcnt cropped keystroke",
        )


def test_eeglab_suite_cnt_recordings(
    run_mode: str,
    eeglab_suite_root: Path | None,
    shared_cnt_fixtures: dict[str, Any],
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    if eeglab_suite_root is None:
        pytest.skip("eeglab_testcases Neuroscan recordings are not configured")

    ns_dir = eeglab_suite_root / "unittesting_binary/testfiles/neuroscan"
    int32_path = require_real_recording(ns_dir / "TEST32BIT_WITHEVENT.CNT")
    int16_path = require_real_recording(ns_dir / "TEST.CNT")
    int32_str = str(int32_path)
    int16_str = str(int16_path)

    py_fdt = tmp_path / "suite_py_map.fdt"
    mat_fdt = str(shared_cnt_fixtures["matlab_suite_fdt"])

    def build_eight_cases(fdt_str: str) -> list[tuple[Any, ...]]:
        return [
            (int32_str, "dataformat", "int32"),
            (int32_str, "dataformat", "int32", "t1", 0.0, "lddur", 301.0),
            (int32_str, "dataformat", "int32", "t1", 0.0, "sample1", 0.0, "lddur", "301", "ldnsamples", 1000.0),
            (int16_str, "dataformat", "int16"),
            (int16_str, "dataformat", "int16", "memmapfile", fdt_str),
            (int16_str, "dataformat", "int16", "t1", 0.0, "lddur", 227.0),
            (int16_str, "dataformat", "int16", "t1", 0.0, "sample1", 0.0, "lddur", "227", "ldnsamples", 1000.0),
            (int32_str, "keystroke", "on", "dataformat", "int32"),
        ]

    if run_mode == "python":
        for idx, args in enumerate(build_eight_cases(str(py_fdt))):
            cnt_res = loadcnt(args[0], *args[1:])
            assert cnt_res["ldnsamples"] > 0
            if idx == 4:
                assert py_fdt.is_file()
                py_fdt.unlink()
            eeg_res = pop_loadcnt(args[0], *args[1:])
            assert eeg_res["pnts"] == cnt_res["ldnsamples"]
            if idx == 4:
                assert py_fdt.is_file()
                py_fdt.unlink()
    elif run_mode == "matlab":
        runner = request.getfixturevalue("matlab_runner")
        for idx, args in enumerate(build_eight_cases(mat_fdt)):
            cnt_res = runner.call("loadcnt", *args)
            eeg_res = runner.call("pop_loadcnt", *args)
            assert int(mat_number(eeg_res["pnts"])) > 0 and int(mat_number(cnt_res["ldnsamples"])) > 0
            if idx == 4:
                assert bool(mat_number(cnt_res["memmapfile_exists"]))
    else:
        runner = request.getfixturevalue("matlab_runner")
        # Upstream parity cases from eegprep's test_binary_recording_reference.py
        ref_cases = (
            ("int32", int32_str, ("dataformat", "int32"), [(0, 184045.0)]),
            ("int32-crop", int32_str, ("dataformat", "int32", "t1", 0.0, "lddur", 301.0), [(2, 160625.0), (0, 184045.0)]),
            ("int16", int16_str, ("dataformat", "int16"), [(0, 227240.0)]),
        )
        for label, filename, opts, outside in ref_cases:
            mat_cnt = runner.call("loadcnt", filename, *opts)
            py_cnt = loadcnt(filename, *opts)
            events = mat_records(mat_cnt["event"])
            count = len(py_cnt["event"])
            assert mat_cnt_events(events[count:]) == outside
            assert all(offset >= py_cnt["ldnsamples"] for _, offset in outside)
            assert_same_cnt(py_cnt, {**mat_cnt, "event": events[:count]}, label=f"suite loadcnt {label}")

            mat_eeg = runner.call("pop_loadcnt", filename, *opts)
            py_eeg = pop_loadcnt(filename, *opts)
            assert_cnt_eeg(py_eeg, mat_eeg, label=f"suite pop_loadcnt {label}")

        assert_cnt_eeg(
            pop_loadcnt(int32_str, "keystroke", "on", "dataformat", "int32"),
            runner.call("pop_loadcnt", int32_str, "keystroke", "on", "dataformat", "int32"),
            label="suite pop_loadcnt keystroke",
        )

        # Forms 3 and 7 (1000-sample crops) and Form 6 (113500-sample prefix before 40-sample block tail)
        for form_idx, args in ((3, build_eight_cases("")[2]), (7, build_eight_cases("")[6])):
            assert_same_cnt(
                loadcnt(args[0], *args[1:]),
                runner.call("loadcnt", *args),
                label=f"suite loadcnt form {form_idx}",
                filter_expected_events_in_range=True,
            )
        form6_args = build_eight_cases("")[5]
        py_f6 = loadcnt(form6_args[0], *form6_args[1:])
        mat_f6 = runner.call("loadcnt", *form6_args)
        assert_same_samples(py_f6["data"], mat_f6["data"][:, : py_f6["ldnsamples"]], label="suite loadcnt form 6 prefix")


def test_loadcnt_reads_int32_channel_blocks_by_byte_width(python_only: None, tmp_path: Path) -> None:
    counts = np.asarray(
        [
            [1, 2, 3, 4, 5, 6, 7],
            [101, 102, 103, 104, 105, 106, 107],
            [-1, -2, -3, -4, -5, -6, -7],
        ],
        dtype=np.int32,
    )
    path = write_cnt(tmp_path / "blocked.cnt", counts, dataformat="int32", rate=250, block_samples=3)
    loaded = loadcnt(path, dataformat="int32", scale="off", sample1=2, ldnsamples=4)

    np.testing.assert_array_equal(loaded["data"], counts[:, 2:6])
    assert loaded["header"]["channeloffset"] == 12
    assert loaded["header"]["block_samples"] == 3


def test_loadcnt_warns_and_truncates_nonzero_start_at_end_of_recording(
    python_only: None,
    shared_cnt_fixtures: dict[str, Any],
) -> None:
    int16_file = Path(shared_cnt_fixtures["int16_file"])
    int32_file = Path(shared_cnt_fixtures["int32_file"])
    counts16 = np.asarray(shared_cnt_fixtures["counts16"])
    counts32 = np.asarray(shared_cnt_fixtures["counts32"])

    for path, fmt, counts in ((int16_file, "int16", counts16), (int32_file, "int32", counts32)):
        with pytest.warns(RuntimeWarning, match="only 5 remain; truncating"):
            loaded = loadcnt(path, dataformat=fmt, scale="off", sample1=1195, ldnsamples=20)
        np.testing.assert_array_equal(loaded["data"], counts[:, -5:])
        assert loaded["ldnsamples"] == 5


def test_pop_loadcnt_dialog_spec(python_only: None) -> None:
    spec = pop_loadcnt_dialog_spec()
    assert spec.function_name == "pop_loadcnt"
    assert [ctrl.tag for ctrl in spec.controls if ctrl.tag] == ["dataformat", "t1", "lddur", "keystroke"]
