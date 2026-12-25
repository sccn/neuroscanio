"""Plugin manifest and EEGPrep discovery tests for eeglab_neuroscanio."""

from __future__ import annotations

import importlib
from importlib import metadata
import json
from pathlib import Path

from eegprep.extension_manifest import parse_plugin_manifest
from eegprep.extension_testing import ExtensionTestHarness
from eegprep.extensions import ExtensionRegistry, ExtensionStatus

import eeglab_neuroscanio

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "eeglab_neuroscanio"
MANIFEST_PATH = PKG_DIR / "eeglab_plugin.json"


def test_plugin_manifest_targets_and_help_files(python_only: None) -> None:
    assert MANIFEST_PATH.is_file()
    raw = json.loads(MANIFEST_PATH.read_text("utf-8"))
    manifest = parse_plugin_manifest(raw, package="eeglab_neuroscanio", root=PKG_DIR)

    assert manifest.name == "neuroscanio"
    assert manifest.display_name == "neuroscanio"
    assert len(manifest.functions) == 4
    assert set(eeglab_neuroscanio.__all__) == {"loadcnt", "loadeeg", "pop_loadcnt", "pop_loadeeg"}

    by_name = {fn.name: fn for fn in manifest.functions}
    assert set(by_name) == {"pop_loadcnt", "pop_loadeeg", "loadcnt", "loadeeg"}
    assert by_name["pop_loadcnt"].menu == ("File", "Import data")
    assert by_name["pop_loadcnt"].label == "From Neuroscan .CNT file"
    assert by_name["pop_loadcnt"].kind == "import"

    assert by_name["pop_loadeeg"].menu == ("File", "Import data")
    assert by_name["pop_loadeeg"].label == "From Neuroscan .EEG file"
    assert by_name["pop_loadeeg"].kind == "import"

    assert by_name["loadcnt"].menu == ()
    assert by_name["loadeeg"].menu == ()

    for fn in manifest.functions:
        help_file = PKG_DIR / fn.help_path
        assert help_file.is_file() and help_file.stat().st_size > 0
        module = importlib.import_module(fn.module)
        target = getattr(module, fn.attr)
        assert callable(target)
        assert getattr(eeglab_neuroscanio, fn.name) is target


def test_installed_plugin_is_discovered_by_eegprep(python_only: None) -> None:
    registry = ExtensionRegistry(include_bundled=False)
    registry.discover()
    record = registry.get("neuroscanio")

    assert record is not None and record.status == ExtensionStatus.INSTALLED, record and record.errors
    assert record.spec is not None
    assert record.spec.version == metadata.version("eeglab_neuroscanio") == "1.8"
    assert [(menu.path, menu.label, menu.action) for menu in record.spec.menus] == [
        (("File", "Import data"), "From Neuroscan .CNT file", "pop_loadcnt"),
        (("File", "Import data"), "From Neuroscan .EEG file", "pop_loadeeg"),
    ]
    assert {action.name for action in record.spec.actions} == {"pop_loadcnt", "pop_loadeeg", "loadcnt", "loadeeg"}
    assert {pop_fn.name for pop_fn in record.spec.pop_functions} == {"pop_loadcnt", "pop_loadeeg"}
    assert len(record.spec.help_resources) == 4
    for resource in record.spec.help_resources:
        assert resource.exists()
        assert len(resource.read_text().strip()) > 0

    ExtensionTestHarness(record.spec).assert_all_static_contracts()
