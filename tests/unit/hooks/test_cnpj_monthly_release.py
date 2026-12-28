from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from janus.checkpoints import CheckpointStore
from janus.hooks.receita_federal import CnpjMonthlyReleaseHook
from janus.models import ExecutionPlan, RunContext
from janus.registry.loader import load_registry
from janus.strategies.files import DiscoveredFile, FileDiscoveryError
from janus.strategies.files.discovery import _filter_discovered_files, _select_files

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ID = "receita_federal__cnpj__simples_incremental"
SHARE = "https://arquivos.receitafederal.gov.br/public.php/dav/files/token"


def _file(folder: str, filename: str = "Simples.zip") -> DiscoveredFile:
    return DiscoveredFile(
        source_kind="remote",
        location=f"{SHARE}/{folder}/{filename}",
        filename=filename,
        format="binary",
    )


@pytest.fixture
def plan(tmp_path: Path) -> ExecutionPlan:
    """The checked-in source, with its state under a temporary metadata zone."""
    source = load_registry(PROJECT_ROOT).get_source(SOURCE_ID, include_disabled=True)
    metadata = replace(source.outputs.metadata, path=str(tmp_path / "metadata"))
    source = replace(source, outputs=replace(source.outputs, metadata=metadata))
    context = RunContext.create(
        run_id="run-cnpj",
        environment="local",
        project_root=tmp_path,
        started_at=datetime(2026, 12, 28, tzinfo=UTC),
    )
    return ExecutionPlan.from_source_config(source, context)


def test_checked_in_pattern_selects_only_the_october_release(plan: ExecutionPlan) -> None:
    folders = ("2023-05", "2026-09", "2026-10", "2026-11", "2026-12")
    files = [_file(folder) for folder in folders]
    files.append(_file("2026-12", "Empresas0.zip"))

    kept = _filter_discovered_files(files, plan.source_config.access.remote_file_pattern)

    assert [file.location.split("/")[-2] for file in kept] == ["2026-10"]


def test_each_run_takes_the_next_release_after_the_checkpoint(plan: ExecutionPlan) -> None:
    store = CheckpointStore()
    listing = [_file("2026-12"), _file("2026-10"), _file("2026-11")]
    loaded = []

    for _ in listing:
        discovered = CnpjMonthlyReleaseHook().discovered_files(plan, listing)
        selected = _select_files(plan, discovered, store.load(plan))
        assert len(selected) == 1
        loaded.append(selected[0].version)
        store.save(plan, selected[0].version)

    assert loaded == ["2026-10", "2026-11", "2026-12"]
    with pytest.raises(FileDiscoveryError, match="newer than the checkpoint 2026-12"):
        CnpjMonthlyReleaseHook().discovered_files(plan, listing)


def test_every_file_of_one_release_is_taken_together(plan: ExecutionPlan) -> None:
    listing = [
        _file("2026-11", "Empresas0.zip"),
        _file("2026-10", "Empresas0.zip"),
        _file("2026-10", "Empresas1.zip"),
    ]

    taken = CnpjMonthlyReleaseHook().discovered_files(plan, listing)

    assert [(file.version, file.filename) for file in taken] == [
        ("2026-10", "Empresas0.zip"),
        ("2026-10", "Empresas1.zip"),
    ]


def test_an_empty_listing_stays_empty(plan: ExecutionPlan) -> None:
    assert CnpjMonthlyReleaseHook().discovered_files(plan, []) == ()


@pytest.mark.parametrize("folder", ["latest", "2026-13", "202612"])
def test_a_file_outside_a_release_folder_is_refused(plan: ExecutionPlan, folder: str) -> None:
    with pytest.raises(FileDiscoveryError, match="not inside a YYYY-MM release folder"):
        CnpjMonthlyReleaseHook().discovered_files(plan, [_file(folder)])
