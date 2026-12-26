"""Pytest configuration, headless MATLAB R2025b batch runner, fixtures, and parity comparators."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

import numpy as np
import pytest
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parent.parent
MATLAB_BATCH_DIR = REPO_ROOT / "tests" / "matlab"
_LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--backend",
        action="store",
        default=None,
        choices=("python", "matlab", "both"),
        help="Execution backend: python, matlab, or both (default: run python plus matlab/parity if available).",
    )
    parser.addoption(
        "--eeglab-root",
        action="store",
        default=None,
        help="Path to EEGLAB checkout containing eeglab.m (overrides EEGLAB_PATH).",
    )
    parser.addoption(
        "--eeglab-suite-root",
        action="store",
        default=None,
        help="Path to eeglab_testcases checkout (overrides EEGLAB_TESTCASES).",
    )


def resolve_matlab_bin() -> Path | None:
    if "MATLAB_BIN" in os.environ:
        raw = os.environ["MATLAB_BIN"].strip()
        if not raw:
            return None
        candidate = Path(raw).expanduser()
        return candidate if candidate.is_file() and os.access(candidate, os.X_OK) else None
    default_r2025b = Path("/Applications/MATLAB_R2025b.app/bin/matlab")
    if default_r2025b.is_file() and os.access(default_r2025b, os.X_OK):
        return default_r2025b
    found = shutil.which("matlab")
    return Path(found) if found else None


def resolve_eeglab_root(config: pytest.Config) -> Path | None:
    cli = config.getoption("--eeglab-root")
    if cli is not None:
        raw = str(cli).strip()
        if not raw:
            return None
        candidate = Path(raw).expanduser().resolve()
        return candidate if (candidate / "eeglab.m").is_file() else None
    if "EEGLAB_PATH" in os.environ:
        raw = os.environ["EEGLAB_PATH"].strip()
        if not raw:
            return None
        candidate = Path(raw).expanduser().resolve()
        return candidate if (candidate / "eeglab.m").is_file() else None
    fallback = Path("/Users/arno/GitHub/core_eeg/eeglab")
    return fallback.resolve() if (fallback / "eeglab.m").is_file() else None


def resolve_suite_root(config: pytest.Config) -> Path | None:
    cli = config.getoption("--eeglab-suite-root")
    if cli is not None:
        raw = str(cli).strip()
        if not raw:
            return None
        candidate = Path(raw).expanduser().resolve()
        return candidate if (candidate / "unittesting_binary/testfiles/neuroscan").is_dir() else None
    if "EEGLAB_TESTCASES" in os.environ:
        raw = os.environ["EEGLAB_TESTCASES"].strip()
        if not raw:
            return None
        candidate = Path(raw).expanduser().resolve()
        return candidate if (candidate / "unittesting_binary/testfiles/neuroscan").is_dir() else None
    fallback = Path("/Users/arno/GitHub/core_eeg/eeglab_testcases")
    return fallback.resolve() if (fallback / "unittesting_binary/testfiles/neuroscan").is_dir() else None


def pytest_configure(config: pytest.Config) -> None:
    matlab_bin = resolve_matlab_bin()
    eeglab_root = resolve_eeglab_root(config)
    suite_root = resolve_suite_root(config)
    has_matlab = matlab_bin is not None and eeglab_root is not None

    backend_opt = config.getoption("--backend")
    if backend_opt in ("matlab", "both") and not has_matlab:
        raise pytest.UsageError(
            f"--backend={backend_opt} requested, but headless MATLAB ({matlab_bin}) "
            f"or EEGLAB ({eeglab_root}) is unavailable."
        )

    config._neuroscan_matlab_bin = matlab_bin  # type: ignore[attr-defined]
    config._neuroscan_eeglab_root = eeglab_root  # type: ignore[attr-defined]
    config._neuroscan_suite_root = suite_root  # type: ignore[attr-defined]
    config._neuroscan_has_matlab = has_matlab  # type: ignore[attr-defined]


@pytest.fixture(params=("python", "matlab", "parity"))
def run_mode(request: pytest.FixtureRequest) -> str:
    mode = str(request.param)
    backend_opt = request.config.getoption("--backend")
    has_matlab = bool(request.config._neuroscan_has_matlab)  # type: ignore[attr-defined]

    if mode == "python":
        if backend_opt == "matlab":
            pytest.skip("--backend=matlab selected")
        return mode
    if mode == "matlab":
        if backend_opt == "python":
            pytest.skip("--backend=python selected")
        if not has_matlab:
            pytest.skip("MATLAB and EEGLAB are unavailable")
        return mode
    if mode == "parity":
        if backend_opt in ("python", "matlab"):
            pytest.skip(f"--backend={backend_opt} selected")
        if not has_matlab:
            pytest.skip("MATLAB and EEGLAB are unavailable")
        return mode
    raise ValueError(f"Unexpected run_mode {mode!r}")


@pytest.fixture
def python_only(request: pytest.FixtureRequest) -> None:
    if request.config.getoption("--backend") == "matlab":
        pytest.skip("Python-only unit test skipped when --backend=matlab")


@pytest.fixture(scope="session")
def eeglab_suite_root(pytestconfig: pytest.Config) -> Path | None:
    return pytestconfig._neuroscan_suite_root  # type: ignore[attr-defined]


def write_cnt(
    path: Path,
    counts: np.ndarray,
    *,
    dataformat: str,
    rate: int,
    block_samples: int = 1,
    baselines: tuple[int, ...] | None = None,
    sensitivities: tuple[float, ...] | None = None,
    calibrations: tuple[float, ...] | None = None,
    events: list[dict[str, int | float]] | None = None,
    header_samples: int | None = None,
    event_type: int = 2,
) -> Path:
    counts = np.asarray(counts)
    channels, samples = counts.shape
    dtype = np.dtype("<i2" if dataformat == "int16" else "<i4")
    baselines = baselines or tuple(10 * (index + 1) for index in range(channels))
    sensitivities = sensitivities or tuple(2.0 + index for index in range(channels))
    calibrations = calibrations or tuple(102.4 + 10 * index for index in range(channels))
    events = events or []

    setup = bytearray(900)
    setup[0:12] = b"Version 3.0\x00"
    setup[121:128] = b"Subject"
    setup[205:212] = b"Session"
    struct.pack_into("<H", setup, 370, channels)
    struct.pack_into("<H", setup, 376, rate)
    struct.pack_into("<I", setup, 864, samples if header_samples is None else header_samples)
    struct.pack_into("<i", setup, 894, 1 if block_samples == 1 else block_samples * dtype.itemsize)

    channel_headers = bytearray(75 * channels)
    for index in range(channels):
        offset = index * 75
        label = f"E{index + 1}".encode()
        channel_headers[offset : offset + len(label)] = label
        struct.pack_into("<H", channel_headers, offset + 15, index + 1)
        struct.pack_into("<f", channel_headers, offset + 19, float(index))
        struct.pack_into("<f", channel_headers, offset + 23, float(-index))
        struct.pack_into("<h", channel_headers, offset + 47, baselines[index])
        struct.pack_into("<f", channel_headers, offset + 59, sensitivities[index])
        struct.pack_into("<f", channel_headers, offset + 71, calibrations[index])

    payload = bytearray()
    for start in range(0, samples, block_samples):
        stop = min(start + block_samples, samples)
        payload.extend(np.asarray(counts[:, start:stop], dtype=dtype).ravel(order="C").tobytes())

    data_offset = 900 + len(channel_headers)
    event_position = data_offset + len(payload)
    struct.pack_into("<I", setup, 886, event_position)
    event_records = bytearray()
    for event in events:
        keypad_accept = (int(event.get("accept_ev1", 0)) << 4) | int(event.get("keypad", 0))
        event_offset = (
            int(event["sample"])
            if event_type == 3
            else data_offset + int(event["sample"]) * channels * dtype.itemsize
        )
        if event_type == 1:
            event_records.extend(
                struct.pack(
                    "<HBBi",
                    int(event.get("stimtype", 0)),
                    int(event.get("keyboard", 0)),
                    keypad_accept,
                    event_offset,
                )
            )
        else:
            event_records.extend(
                struct.pack(
                    "<HBBihhfbbb",
                    int(event.get("stimtype", 0)),
                    int(event.get("keyboard", 0)),
                    keypad_accept,
                    event_offset,
                    int(event.get("type", 0)),
                    int(event.get("code", 0)),
                    float(event.get("latency", 0)),
                    int(event.get("epochevent", 0)),
                    int(event.get("accept", 0)),
                    int(event.get("accuracy", 0)),
                )
            )
    table = struct.pack("<BII", event_type, len(event_records), 0) + event_records
    path.write_bytes(setup + channel_headers + payload + table)
    return path


def write_neuroscan_eeg(
    path: Path,
    *,
    dtype: str = "short",
    truncate_second: bool = False,
    points: int = 51,
    srate: int = 100,
    xmin: float = -0.125,
    xmax: float = 0.375,
    rts: tuple[float, float] = (0.125, 0.25),
) -> tuple[np.ndarray, np.ndarray]:
    header = bytearray(900)
    header[:8] = b"VERSION3"
    struct.pack_into("<H", header, 362, 2)
    struct.pack_into("<H", header, 368, points)
    struct.pack_into("<H", header, 370, 2)
    struct.pack_into("<H", header, 376, srate)
    struct.pack_into("<f", header, 505, xmin)
    struct.pack_into("<f", header, 509, xmax)
    if dtype == "int32":
        struct.pack_into("<i", header, 12, 100)
        header[152] = 1

    electrode_headers = bytearray()
    for label, baseline, sensitivity, calibration in [("Fz", 100, 2.0, 1.0), ("Cz", 200, 4.0, 2.0)]:
        record = bytearray(75)
        record[: len(label)] = label.encode("ascii")
        struct.pack_into("<H", record, 47, baseline)
        struct.pack_into("<f", record, 59, sensitivity)
        struct.pack_into("<f", record, 71, calibration)
        electrode_headers.extend(record)

    idx = np.arange(1, points + 1, dtype=np.int32)
    first = np.vstack([100 + idx, 200 + 2 * idx])
    second = np.vstack([150 + idx, 250 + 2 * idx])
    raw_dtype = np.dtype("<i2" if dtype == "short" else "<i4")
    output = bytearray(header + electrode_headers)
    output.extend(struct.pack("<BHHfHH", 1, 11, 1, float(rts[0]), 21, 0))
    output.extend(first.astype(raw_dtype).reshape(-1, order="F").tobytes())
    output.extend(struct.pack("<BHHfHH", 0, 12, 0, float(rts[1]), 22, 0))
    second_bytes = second.astype(raw_dtype).reshape(-1, order="F").tobytes()
    output.extend(second_bytes[: len(second_bytes) // 2] if truncate_second else second_bytes)
    path.write_bytes(output)
    return first, second


@pytest.fixture(scope="session")
def shared_cnt_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    folder = tmp_path_factory.mktemp("cnt_shared")
    samples = 1200
    counts16 = np.vstack(
        [
            np.arange(samples, dtype=np.int16) - 600,
            400 - np.arange(samples, dtype=np.int16),
        ]
    )
    counts32 = np.vstack(
        [
            np.arange(samples, dtype=np.int32) * 1000 - 500_000,
            300_000 - np.arange(samples, dtype=np.int32) * 250,
        ]
    )
    events = [
        {"stimtype": 7, "sample": 0, "code": 70},
        {"stimtype": 0, "keyboard": 4, "sample": 10},
        {"stimtype": 0, "keypad": 3, "sample": 20},
        {"stimtype": 99, "accept_ev1": 14, "sample": 30},
        {"stimtype": 8, "sample": 1100},
    ]
    int16_file = write_cnt(
        folder / "TEST.CNT",
        counts16,
        dataformat="int16",
        rate=1,
        block_samples=5,
        events=events,
        event_type=1,
    )
    int32_file = write_cnt(
        folder / "TEST32BIT_WITHEVENT.CNT",
        counts32,
        dataformat="int32",
        rate=1,
        events=events,
    )
    sensitivity = float(np.float32(12.849507))
    calibration_file = write_cnt(
        folder / "calibration.cnt",
        np.array([[38513]], dtype=np.int32),
        dataformat="int32",
        rate=128,
        baselines=(0,),
        sensitivities=(sensitivity,),
        calibrations=(1.0,),
    )
    type3_file = write_cnt(
        folder / "type3.cnt",
        np.arange(20, dtype=np.int32).reshape(2, 10),
        dataformat="int32",
        rate=10,
        events=[{"stimtype": 1, "sample": 0}, {"stimtype": 2, "sample": 9}],
        event_type=3,
    )
    return {
        "folder": folder,
        "int16_file": int16_file,
        "int32_file": int32_file,
        "counts16": counts16,
        "counts32": counts32,
        "calibration_file": calibration_file,
        "calibration_sensitivity": sensitivity,
        "type3_file": type3_file,
        "seek16_file": write_cnt(folder / "seek16.cnt", counts16, dataformat="int16", rate=1000, events=events, event_type=1),
        "seek16_block_file": write_cnt(
            folder / "seek16_block.cnt", counts16, dataformat="int16", rate=1000, block_samples=5, events=events, event_type=1
        ),
        "seek32_file": write_cnt(folder / "seek32.cnt", counts32, dataformat="int32", rate=1000, events=events),
        "seek16_fdt": folder / "seek16.fdt",
        "seek32_fdt": folder / "seek32.fdt",
        "seek_repo_fdt": folder / "seek_repo.fdt",
        "matlab_fdt": folder / "matlab_map.fdt",
        "matlab_fdt32": folder / "matlab_map32.fdt",
        "matlab_suite_fdt": folder / "matlab_suite_map.fdt",
    }


@pytest.fixture(scope="session")
def shared_eeg_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    folder = tmp_path_factory.mktemp("eeg_shared")
    short_file = folder / "complete_short.eeg"
    first_short, second_short = write_neuroscan_eeg(short_file, dtype="short")
    int32_file = folder / "complete_int32.eeg"
    first_int32, second_int32 = write_neuroscan_eeg(int32_file, dtype="int32")
    order_file = folder / "latency_order.eeg"
    write_neuroscan_eeg(order_file, dtype="short", rts=(-0.0625, 0.25))
    return {
        "folder": folder,
        "short_file": short_file,
        "first_short": first_short,
        "second_short": second_short,
        "int32_file": int32_file,
        "first_int32": first_int32,
        "second_int32": second_int32,
        "order_file": order_file,
    }


def _arg_key(arg: Any) -> Any:
    if arg is None:
        return ("empty",)
    if isinstance(arg, Path):
        return ("str", str(arg))
    if isinstance(arg, str):
        return ("str", arg)
    if isinstance(arg, (int, float, np.number)):
        return ("num", float(arg))
    if isinstance(arg, (list, tuple, np.ndarray)):
        items = tuple(float(x) for x in np.asarray(arg, dtype=float).ravel())
        return ("seq", items)
    raise TypeError(f"Unsupported MATLAB batch argument: {arg!r}")


def _encode_mat_arg(arg: Any) -> Any:
    if arg is None:
        return np.empty((0, 0), dtype=np.float64)
    if isinstance(arg, Path):
        return str(arg)
    if isinstance(arg, str):
        return arg
    if isinstance(arg, (int, float, np.number)):
        return np.float64(arg)
    if isinstance(arg, (list, tuple, np.ndarray)):
        arr = np.asarray(arg, dtype=np.float64).ravel()
        if arr.size == 0:
            return np.empty((0, 0), dtype=np.float64)
        return arr.reshape(1, -1)
    raise TypeError(f"Unsupported MATLAB batch argument: {arg!r}")


def _matlab_quote(text: str) -> str:
    escaped = text.replace("'", "''")
    return f"'{escaped}'"


class MatlabBatchRunner:
    """Runs Neuroscan MATLAB calls in a single headless `matlab -nodisplay -batch` subprocess."""

    def __init__(
        self,
        matlab_bin: Path,
        eeglab_root: Path,
        work_dir: Path,
        preplanned_calls: list[tuple[str, tuple[Any, ...]]],
    ) -> None:
        self.matlab_bin = matlab_bin
        self.eeglab_root = eeglab_root
        self.work_dir = work_dir
        self._preplanned = preplanned_calls
        self._preplanned_ran = False
        self._preplanned_error: Exception | None = None
        self._batch_index = 0
        self._result_paths: dict[tuple[str, tuple[Any, ...]], Path] = {}
        self._loaded_cache: dict[tuple[str, tuple[Any, ...]], dict[str, Any]] = {}

    def call(self, func: str, *args: Any) -> dict[str, Any]:
        key = (func, tuple(_arg_key(a) for a in args))
        if self._preplanned_error is not None:
            raise self._preplanned_error
        if not self._preplanned_ran:
            self._preplanned_ran = True
            try:
                self._execute_batch(self._preplanned)
            except Exception as exc:
                self._preplanned_error = exc
                raise
        if key not in self._result_paths:
            self._execute_batch([(func, args)])
        if key not in self._loaded_cache:
            raw = sio.loadmat(self._result_paths[key], squeeze_me=False)
            self._loaded_cache[key] = {k: v for k, v in raw.items() if not k.startswith("__")}
        return self._loaded_cache[key]

    def _execute_batch(self, calls: list[tuple[str, tuple[Any, ...]]]) -> None:
        unique_calls: list[tuple[tuple[str, tuple[Any, ...]], str, tuple[Any, ...]]] = []
        seen: set[tuple[str, tuple[Any, ...]]] = set(self._result_paths)
        for func, args in calls:
            key = (func, tuple(_arg_key(a) for a in args))
            if key not in seen:
                seen.add(key)
                unique_calls.append((key, func, args))
        if not unique_calls:
            return

        self._batch_index += 1
        batch_dir = self.work_dir / f"batch_{self._batch_index}"
        out_dir = batch_dir / "out"
        batch_dir.mkdir(parents=True, exist_ok=True)
        in_mat = batch_dir / "jobs.mat"

        jobs_cells = np.empty((1, len(unique_calls)), dtype=object)
        for idx, (_key, func, args) in enumerate(unique_calls):
            encoded_args = np.empty((1, len(args)), dtype=object)
            for arg_idx, arg in enumerate(args):
                encoded_args[0, arg_idx] = _encode_mat_arg(arg)
            jobs_cells[0, idx] = {"func": func, "args": encoded_args}
        sio.savemat(in_mat, {"jobs": jobs_cells})

        matlab_cmd = (
            f"addpath({_matlab_quote(str(MATLAB_BATCH_DIR))}); "
            f"run_neuroscan_batch({_matlab_quote(str(self.eeglab_root))}, "
            f"{_matlab_quote(str(REPO_ROOT))}, "
            f"{_matlab_quote(str(in_mat))}, "
            f"{_matlab_quote(str(out_dir))});"
        )
        completed = subprocess.run(
            [str(self.matlab_bin), "-nodisplay", "-batch", matlab_cmd],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Headless MATLAB batch failed (exit {completed.returncode}):\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )

        for idx, (key, _func, _args) in enumerate(unique_calls, start=1):
            res_path = out_dir / f"res_{idx:04d}.mat"
            if not res_path.is_file():
                raise RuntimeError(f"MATLAB batch did not write expected output {res_path}")
            self._result_paths[key] = res_path


# Share the exact argument tuples between the tests and the single MATLAB batch.
def cnt_start_calls(fix: dict[str, Any]) -> list[tuple[str, tuple[Any, ...]]]:
    i16 = (str(fix["seek16_file"]), "dataformat", "int16")
    block = (str(fix["seek16_block_file"]), "dataformat", "int16")
    i32 = (str(fix["seek32_file"]), "dataformat", "int32")
    samples = ("sample1", 1005.0, "ldnsamples", 100.0)
    seconds = ("t1", 1.005, "lddur", 0.1)
    return [
        ("loadcnt", (*i16, "scale", "off", *samples)),
        ("loadcnt", (*i16, "scale", "off", *seconds)),
        ("loadcnt", (*i32, "scale", "off", *samples)),
        ("loadcnt", (*block, "scale", "off", *samples)),
        ("loadcnt", (*i16, "scale", "off", *samples, "memmapfile", str(fix["seek16_fdt"]))),
        ("loadcnt", (*i32, "scale", "off", *samples, "memmapfile", str(fix["seek32_fdt"]))),
        ("pop_loadcnt", (*block, *seconds)),
        ("pop_loadcnt", (*i32, *samples, "memmapfile", str(fix["seek32_fdt"]))),
    ]


CNT_START_ERRORS = [
    ("sample1", 1e6, "loadcnt:SeekError"),
    ("sample1", 10.5, "loadcnt:InvalidStart"),
    ("sample1", -1.0, "loadcnt:InvalidStart"),
    ("t1", -1.0, "loadcnt:InvalidStart"),
    ("t1", -0.0001, "loadcnt:InvalidStart"),  # Would round to sample zero.
]


def cnt_error_args(fix: dict[str, Any], key: str, value: float) -> tuple[Any, ...]:
    return (str(fix["seek16_file"]), "dataformat", "int16", key, value, "ldnsamples", 10.0)


def repo_start_args(path: str, fdt: Path) -> list[tuple[Any, ...]]:
    base = (path, "dataformat", "int32", "scale", "off")
    samples = (*base, "sample1", 1001.0, "ldnsamples", 1000.0)
    return [
        samples,
        (*samples, "memmapfile", str(fdt)),
        (*base, "t1", 2.002, "lddur", 2.0),
        (*base, "t1", 2.0014, "lddur", 2.0),  # 1000.7 samples rounds to 1001.
    ]


def suite_start_args(path: Path) -> list[tuple[int, tuple[Any, ...]]]:
    base = (str(path), "dataformat", "int16", "scale", "off")
    return [
        (8040, (*base, "sample1", 8040.0, "ldnsamples", 40.0)),
        (129040, (*base, "sample1", 129040.0, "ldnsamples", 40.0)),
        (129040, (*base, "t1", 129.04, "lddur", 0.04)),
    ]


def _build_preplanned_calls(
    cnt_fix: dict[str, Any],
    eeg_fix: dict[str, Any],
    suite_root: Path | None,
) -> list[tuple[str, tuple[Any, ...]]]:
    calls: list[tuple[str, tuple[Any, ...]]] = []
    int16_cnt = str(cnt_fix["int16_file"])
    int32_cnt = str(cnt_fix["int32_file"])
    cal_cnt = str(cnt_fix["calibration_file"])
    type3_cnt = str(cnt_fix["type3_file"])
    mat_fdt = str(cnt_fix["matlab_fdt"])
    mat_fdt32 = str(cnt_fix["matlab_fdt32"])

    # Synthetic CNT calls
    wrapper_cnt_cases = [
        (int32_cnt, "dataformat", "int32"),
        (int32_cnt, "dataformat", "int32", "t1", 0.0, "lddur", 301.0),
        (int32_cnt, "dataformat", "int32", "t1", 0.0, "sample1", 0.0, "lddur", "301", "ldnsamples", 1000.0),
        (int16_cnt, "dataformat", "int16"),
        (int16_cnt, "dataformat", "int16", "memmapfile", mat_fdt),
        (int16_cnt, "dataformat", "int16", "t1", 0.0, "lddur", 227.0),
        (int16_cnt, "dataformat", "int16", "t1", 0.0, "lddur", 225.0),
        (int16_cnt, "dataformat", "int16", "t1", 0.0, "sample1", 0.0, "lddur", "227", "ldnsamples", 1000.0),
        (int32_cnt, "keystroke", "on", "dataformat", "int32"),
        (int32_cnt, "dataformat", "int32", "memmapfile", mat_fdt32),
    ]
    for case in wrapper_cnt_cases:
        calls.append(("pop_loadcnt", case))
    calls.extend(
        [
            ("loadcnt", (int16_cnt, "dataformat", "int16", "scale", "off", "precision", "double")),
            ("loadcnt", (int16_cnt, "dataformat", "auto", "precision", "single")),
            ("loadcnt", (cal_cnt, "dataformat", "int32", "precision", "single")),
            ("pop_loadcnt", (int32_cnt, "dataformat", "int32", "t1", 200.0, "sample1", 10.0, "ldnsamples", 21.0, "keystroke", "on")),
            ("loadcnt", (type3_cnt, "dataformat", "int32")),
            ("pop_loadcnt", (type3_cnt, "dataformat", "int32")),
            ("loadcnt", (int32_cnt, "dataformat", "int32", "scale", "off", "sample1", 0.0, "ldnsamples", 1500.0)),
        ]
    )

    # Repository data/test.cnt calls
    repo_cnt = str(REPO_ROOT / "data" / "test.cnt")
    if Path(repo_cnt).is_file():
        calls.extend(
            [
                ("loadcnt", (repo_cnt,)),
                ("pop_loadcnt", (repo_cnt,)),
                ("pop_loadcnt", (repo_cnt, "keystroke", "on")),
                ("loadcnt", (repo_cnt, "sample1", 500.0, "ldnsamples", 1000.0)),
                ("pop_loadcnt", (repo_cnt, "sample1", 500.0, "ldnsamples", 1000.0)),
                ("loadcnt", (repo_cnt, "t1", 1.0, "lddur", 2.0)),
                ("pop_loadcnt", (repo_cnt, "t1", 1.0, "lddur", 2.0)),
                ("loadcnt", (repo_cnt, "sample1", 6000.0, "ldnsamples", 3500.0)),
                ("pop_loadcnt", (repo_cnt, "sample1", 6000.0, "ldnsamples", 3500.0, "keystroke", "on")),
                ("pop_loadcnt", (repo_cnt, "t1", 12.0, "lddur", 7.0)),
            ]
        )

    # Synthetic .eeg calls
    short_eeg = Path(eeg_fix["short_file"])
    int32_eeg = Path(eeg_fix["int32_file"])
    order_eeg = Path(eeg_fix["order_file"])
    short_dir = f"{short_eeg.parent}{os.sep}"
    int32_dir = f"{int32_eeg.parent}{os.sep}"
    order_dir = f"{order_eeg.parent}{os.sep}"
    calls.extend(
        [
            ("loadeeg", (str(short_eeg), "all", "all", "all", "all", "all", "all", "short")),
            ("loadeeg", (str(int32_eeg),)),
            ("loadeeg", (str(short_eeg), [2], [2], [12], [0], [0.25], [22], "short")),
            ("pop_loadeeg", (short_eeg.name, short_dir)),
            ("pop_loadeeg", (int32_eeg.name, int32_dir)),
            ("pop_loadeeg", (short_eeg.name, short_dir, [2], [2], [12], [22], "short")),
            ("pop_loadeeg", (order_eeg.name, order_dir, [], [1, 2], [], [])),
        ]
    )

    # Optional eeglab_testcases Neuroscan recordings
    if suite_root is not None:
        ns_dir = suite_root / "unittesting_binary/testfiles/neuroscan"
        s_int32 = ns_dir / "TEST32BIT_WITHEVENT.CNT"
        s_int16 = ns_dir / "TEST.CNT"
        s_eeg = ns_dir / "TESTEEG.EEG"
        suite_fdt = str(cnt_fix["matlab_suite_fdt"])
        if s_int32.is_file() and s_int16.is_file():
            suite_cases = [
                (str(s_int32), "dataformat", "int32"),
                (str(s_int32), "dataformat", "int32", "t1", 0.0, "lddur", 301.0),
                (str(s_int32), "dataformat", "int32", "t1", 0.0, "sample1", 0.0, "lddur", "301", "ldnsamples", 1000.0),
                (str(s_int16), "dataformat", "int16"),
                (str(s_int16), "dataformat", "int16", "memmapfile", suite_fdt),
                (str(s_int16), "dataformat", "int16", "t1", 0.0, "lddur", 227.0),
                (str(s_int16), "dataformat", "int16", "t1", 0.0, "sample1", 0.0, "lddur", "227", "ldnsamples", 1000.0),
                (str(s_int32), "keystroke", "on", "dataformat", "int32"),
            ]
            for fn in ("loadcnt", "pop_loadcnt"):
                for case in suite_cases:
                    calls.append((fn, case))
        if s_eeg.is_file():
            calls.extend(
                [
                    ("loadeeg", (str(s_eeg), [1, 2, 3, 4], [1, 2, 3])),
                    ("pop_loadeeg", (s_eeg.name, f"{s_eeg.parent}{os.sep}", [1, 2, 3, 4], [1, 2, 3])),
                ]
            )

    calls.extend(cnt_start_calls(cnt_fix))
    calls.extend(("loadcnt_error", cnt_error_args(cnt_fix, key, value)) for key, value, _ in CNT_START_ERRORS)
    if Path(repo_cnt).is_file():
        calls.extend(("loadcnt", args) for args in repo_start_args(repo_cnt, cnt_fix["seek_repo_fdt"]))
    if suite_root is not None and s_int16.is_file():
        calls.extend(("loadcnt", args) for _, args in suite_start_args(s_int16))
    return calls


@pytest.fixture(scope="session")
def matlab_runner(
    pytestconfig: pytest.Config,
    tmp_path_factory: pytest.TempPathFactory,
    shared_cnt_fixtures: dict[str, Any],
    shared_eeg_fixtures: dict[str, Any],
    eeglab_suite_root: Path | None,
) -> MatlabBatchRunner:
    matlab_bin: Path | None = pytestconfig._neuroscan_matlab_bin  # type: ignore[attr-defined]
    eeglab_root: Path | None = pytestconfig._neuroscan_eeglab_root  # type: ignore[attr-defined]
    if matlab_bin is None or eeglab_root is None:
        pytest.skip("MATLAB and EEGLAB are unavailable")
    work_dir = tmp_path_factory.mktemp("matlab_batch")
    planned = _build_preplanned_calls(shared_cnt_fixtures, shared_eeg_fixtures, eeglab_suite_root)
    return MatlabBatchRunner(matlab_bin, eeglab_root, work_dir, planned)


def require_real_recording(path: Path) -> Path:
    """Return a recording path, failing if missing or if it is an unpulled Git LFS pointer."""
    if not path.is_file():
        pytest.fail(f"Missing Neuroscan test recording: {path}")
    with path.open("rb") as stream:
        prefix = stream.read(len(_LFS_POINTER))
    if prefix.startswith(_LFS_POINTER):
        pytest.fail(f"{path} is a Git LFS pointer, not the binary recording")
    return path


def assert_same_samples(actual: Any, expected: Any, *, label: str) -> None:
    """Require identical numeric samples, including NaNs, and report the maximum absolute gap."""
    expected_array = np.asarray(expected)
    actual_array = np.asarray(actual)
    if actual_array.shape != expected_array.shape:
        raise AssertionError(f"{label} shape {actual_array.shape} != {expected_array.shape}")
    compare_dtype = expected_array.dtype if expected_array.dtype.kind == "f" else np.dtype(float)
    actual_array = actual_array.astype(compare_dtype, copy=False)
    expected_array = expected_array.astype(compare_dtype, copy=False)
    if actual_array.size == 0 or np.array_equal(actual_array, expected_array, equal_nan=True):
        return
    difference = np.nanmax(np.abs(actual_array.astype(np.float64) - expected_array.astype(np.float64)))
    raise AssertionError(f"{label} values differ; max abs diff {difference}")


def assert_same_eeg(actual: dict[str, Any], expected: dict[str, Any], *, label: str) -> None:
    """Compare signal, dimensions, channel labels, and event type/latency."""
    assert_same_samples(actual["data"], expected["data"], label=f"{label} data")
    for field in ("srate", "nbchan", "pnts", "trials", "xmin", "xmax"):
        actual_value = mat_number(actual[field])
        expected_value = mat_number(expected[field])
        if not np.isclose(actual_value, expected_value, rtol=0.0, atol=1e-12):
            raise AssertionError(f"{label} {field} {actual_value} != {expected_value}")
    actual_labels = mat_labels(actual.get("chanlocs"))
    expected_labels = mat_labels(expected.get("chanlocs"))
    if actual_labels != expected_labels:
        raise AssertionError(f"{label} channels {actual_labels} != {expected_labels}")
    actual_events = mat_events(actual.get("event"))
    expected_events = mat_events(expected.get("event"))
    if len(actual_events) != len(expected_events):
        raise AssertionError(f"{label} event count {len(actual_events)} != {len(expected_events)}")
    for idx, ((a_type, a_lat), (e_type, e_lat)) in enumerate(zip(actual_events, expected_events, strict=True)):
        if a_type != e_type or not np.isclose(a_lat, e_lat, rtol=0.0, atol=1e-9):
            raise AssertionError(f"{label} event {idx} {(a_type, a_lat)} != {(e_type, e_lat)}")


def assert_cnt_eeg(python_eeg: dict[str, Any], matlab_eeg: dict[str, Any], *, label: str) -> None:
    """Compare CNT EEG dicts accounting for MATLAB stringifying numeric event types before dropping EOF boundaries."""
    mat_ev = mat_events(matlab_eeg.get("event"))
    if any(isinstance(ev_type, str) for ev_type, _lat in mat_ev):
        events = [dict(event, type=str(event["type"])) for event in python_eeg["event"]]
        assert_same_eeg({**python_eeg, "event": events}, matlab_eeg, label=label)
    else:
        assert_same_eeg(python_eeg, matlab_eeg, label=label)


def assert_same_cnt(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    label: str,
    filter_expected_events_in_range: bool = False,
) -> None:
    """Compare low-level CNT samples, labels, and stimulus offsets."""
    assert_same_samples(actual["data"], expected["data"], label=f"{label} data")
    actual_header = mat_mapping(actual["header"])
    expected_header = mat_mapping(expected["header"])
    if mat_number(actual_header["rate"]) != mat_number(expected_header["rate"]):
        raise AssertionError(f"{label} rate differs")
    ldnsamples = int(mat_number(actual["ldnsamples"]))
    if ldnsamples != int(mat_number(expected["ldnsamples"])):
        raise AssertionError(f"{label} ldnsamples differs")
    actual_labels = mat_string_list(actual["labels"])
    expected_labels = [str(mat_token(electrode["lab"])) for electrode in mat_records(expected["electloc"])]
    if actual_labels != expected_labels:
        raise AssertionError(f"{label} channels {actual_labels} != {expected_labels}")
    actual_events = mat_cnt_events(actual.get("event"))
    expected_events = mat_cnt_events(expected.get("event"))
    if filter_expected_events_in_range:
        expected_events = [(stim, off) for stim, off in expected_events if 0 <= off < ldnsamples]
    if actual_events != expected_events:
        raise AssertionError(f"{label} events {actual_events} != {expected_events}")


def mat_records(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, np.ndarray) and value.size == 0:
        return []
    if isinstance(value, np.ndarray) and value.dtype.names:
        return [{name: record[name] for name in value.dtype.names} for record in np.ravel(value, order="F")]
    if isinstance(value, np.ndarray) and value.dtype == object:
        return list(value.ravel(order="F"))
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def mat_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    records = mat_records(value)
    if len(records) == 1 and isinstance(records[0], dict):
        return records[0]
    raise AssertionError(f"expected one structure, got {type(value).__name__}")


def mat_number(value: Any) -> float | int:
    array = np.asarray(value)
    if array.dtype == object:
        if array.size != 1:
            raise AssertionError(f"expected one number, got {value!r}")
        return mat_number(array.reshape(-1)[0])
    if array.dtype.kind not in "iuf" or array.size != 1:
        raise AssertionError(f"expected one number, got {value!r}")
    return array.reshape(-1)[0].item()


def mat_token(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip()
    array = np.asarray(value)
    if array.dtype == object:
        if array.size == 0:
            return ""
        if array.size == 1:
            return mat_token(array.reshape(-1)[0])
    if array.dtype.kind in "US":
        if array.size == 0:
            return ""
        if array.ndim > 1:
            return "".join(str(item) for item in array.ravel()).strip()
        if array.size == 1:
            return str(array.reshape(-1)[0]).strip()
    if array.size == 1 and array.dtype.kind in "iuf":
        number = float(array.reshape(-1)[0])
        if number.is_integer():
            return int(number)
        return number
    return str(value).strip()


def mat_string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()]
    array = np.asarray(value)
    if array.size == 0:
        return []
    if array.dtype == object or isinstance(value, (list, tuple)):
        return [str(mat_token(item)) for item in np.asarray(value, dtype=object).ravel(order="F")]
    if array.dtype.kind in "US":
        if array.ndim <= 1:
            return [str(item).strip() for item in array.ravel()]
        return ["".join(str(character) for character in row).strip() for row in array]
    raise AssertionError(f"expected text, got {array.dtype}")


def mat_labels(value: Any) -> list[str]:
    return [str(mat_token(record["labels"])) for record in mat_records(value)]


def mat_events(value: Any) -> list[tuple[Any, float]]:
    return [(mat_token(record["type"]), float(mat_number(record["latency"]))) for record in mat_records(value)]


def mat_cnt_events(value: Any) -> list[tuple[int, float]]:
    return [(int(mat_number(record["stimtype"])), float(mat_number(record["offset"]))) for record in mat_records(value)]
