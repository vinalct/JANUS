
from __future__ import annotations

import inspect
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
import yaml

import janus.registry.loader as loader_module
from janus.lineage import compute_config_version
from janus.models.config.policy import DEFAULT_VALIDATION_POLICY
from janus.models.config.strategy_registry import STRATEGY_REGISTRY
from janus.models.source_config import SourceConfig, SourceConfigValidationError
from janus.registry import load_registry
from tests.support.contracts import minimal_contract_yaml

CONFIG_PATH = Path("conf/sources/example/default_policy_parity.yaml")

PROJECT_ROOT = Path(__file__).resolve().parents[3]

_HEADER = f"Invalid source config: {CONFIG_PATH}"

PUBLIC_ACCESS_MESSAGE = (
    "public_access: must be true because JANUS only supports public federal sources in phase 1"
)


def _base_mapping(**overrides: Any) -> dict[str, Any]:
    """A source that loads cleanly, so every failure below is the override's doing."""
    mapping: dict[str, Any] = {
        "source_id": "default_policy_parity",
        "name": "default_policy_parity",
        "owner": "janus",
        "enabled": True,
        "source_type": "api",
        "strategy": "api",
        "strategy_variant": "page_number_api",
        "federation_level": "federal",
        "domain": "example",
        "public_access": True,
        "access": {
            "base_url": "https://example.invalid",
            "path": "/records",
            "method": "GET",
            "format": "json",
            "timeout_seconds": 30,
            "auth": {"type": "none"},
            "pagination": {
                "type": "page_number",
                "page_param": "page",
                "size_param": "page_size",
                "page_size": 100,
            },
            "rate_limit": {"requests_per_minute": 10, "concurrency": 1},
        },
        "extraction": {
            "mode": "full_refresh",
            "retry": {
                "max_attempts": 3,
                "backoff_strategy": "fixed",
                "backoff_seconds": 1,
            },
        },
        "schema": {"contract": "conf/contracts/test/minimal_contract.yaml"},
        "spark": {"input_format": "json", "write_mode": "append"},
        "outputs": {
            "raw": {"path": "data/raw/example/default_policy_parity", "format": "json"},
            "bronze": {"path": "data/bronze/example/default_policy_parity", "format": "iceberg"},
            "metadata": {
                "path": "data/metadata/example/default_policy_parity",
                "format": "json",
            },
        },
        "quality": {},
    }
    mapping.update(overrides)
    return mapping


def _without(field_name: str, **overrides: Any) -> dict[str, Any]:
    mapping = _base_mapping(**overrides)
    del mapping[field_name]
    return mapping


def _write_project_with_contract_status(
    project_root: Path, mapping: dict[str, Any], *, status: str
) -> Path:
    sources_dir = project_root / "conf/sources/example"
    sources_dir.mkdir(parents=True)
    (project_root / "conf/app.yaml").write_text(
        'registry:\n  sources_dir: conf/sources\n  file_pattern: "*.yaml"\n',
        encoding="utf-8",
    )
    contract_path = project_root / "conf/contracts/example/parity.yaml"
    contract_path.parent.mkdir(parents=True)
    contract_path.write_text(
        minimal_contract_yaml().replace("status: active", f"status: {status}"),
        encoding="utf-8",
    )
    mapping["schema"] = {"contract": "conf/contracts/example/parity.yaml"}
    source_path = sources_dir / "source.yaml"
    source_path.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    return source_path


# ── the differential ─────────────────────────────────────────────────────────

BROKEN_CASES: dict[str, tuple[dict[str, Any], str]] = {
    "private_source": (
        _base_mapping(public_access=False),
        f"{_HEADER}\n- {PUBLIC_ACCESS_MESSAGE}",
    ),
    # The subtle one. ``_require_bool`` appends "is required" and returns ``False``, so the
    # policy's ``is False`` identity check then appends the phase-1 message too. Two issues,
    # in that order. A refactor that swapped the identity check for truthiness reports one.
    "missing_public_access": (
        _without("public_access"),
        f"{_HEADER}\n- public_access: is required\n- {PUBLIC_ACCESS_MESSAGE}",
    ),
    "public_access_wrong_type": (
        _base_mapping(public_access="yes"),
        f"{_HEADER}\n- public_access: must be a boolean\n- {PUBLIC_ACCESS_MESSAGE}",
    ),
    "strategy_mismatch": (
        _base_mapping(source_type="api", strategy="catalog"),
        f"{_HEADER}\n"
        "- strategy: must match source_type 'api' for the current JANUS strategy families\n"
        "- strategy_variant: must be one of: metadata_catalog, resource_catalog",
    ),
    # An unrecognised source_type is still a non-empty string, so the pairing rule does see
    # it and does fire. Pinned because it is counter-intuitive, and because a "tidy-up" that
    # hoisted the guard to the call site or widened it would change this output.
    "unknown_source_type": (
        _base_mapping(source_type="graphql"),
        f"{_HEADER}\n"
        "- source_type: must be one of: api, catalog, file\n"
        "- strategy: must match source_type 'graphql' for the current JANUS strategy families",
    ),
    # The empty-guard case proper: an *absent* source_type must not also collect a pairing
    # message on top of "is required". This is what ``source_type and strategy`` buys.
    "missing_source_type": (
        _without("source_type"),
        f"{_HEADER}\n- source_type: is required",
    ),
    "state_federation": (
        _base_mapping(federation_level="state"),
        f"{_HEADER}\n- federation_level: must be one of: federal",
    ),
    "unknown_variant": (
        _base_mapping(strategy_variant="nope"),
        f"{_HEADER}\n"
        "- strategy_variant: must be one of: "
        "cursor_api, date_window_api, offset_api, page_number_api",
    ),
    # Pins the empty rendering an unregistered family produces — the ``.get(..., frozenset())``
    # behaviour the registry preserved.
    "variant_for_unknown_family": (
        _base_mapping(source_type="graphql", strategy="graphql"),
        f"{_HEADER}\n"
        "- source_type: must be one of: api, catalog, file\n"
        "- strategy: must be one of: api, catalog, file\n"
        "- strategy_variant: must be one of: ",
    ),
    # The ordering test. Every single-issue case above passes even if the policy calls were
    # reordered; only a config that trips several rules at once can see it.
    "several_at_once": (
        _base_mapping(
            source_type="api",
            strategy="catalog",
            strategy_variant="nope",
            public_access=False,
            extraction={
                "mode": "nonsense",
                "retry": {
                    "max_attempts": 3,
                    "backoff_strategy": "fixed",
                    "backoff_seconds": 1,
                },
            },
        ),
        f"{_HEADER}\n"
        "- strategy: must match source_type 'api' for the current JANUS strategy families\n"
        "- strategy_variant: must be one of: metadata_catalog, resource_catalog\n"
        f"- {PUBLIC_ACCESS_MESSAGE}\n"
        "- extraction.mode: must be one of: full_refresh, incremental, snapshot",
    ),
}


def test_loader_contract_rule_runs_after_mapping_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The loader checks contract status only after ``from_mapping`` returns cleanly.

    The existing ``several_at_once`` differential continues to pin the order of the four
    mapping-side policy decisions. This loader-only case pins that the structural
    active-contract rule follows successful mapping validation and renders its own issue.
    """
    source_path = _write_project_with_contract_status(tmp_path, _base_mapping(), status="draft")
    calls: list[str] = []
    from_mapping = SourceConfig.from_mapping
    require_active = loader_module._require_active_contract

    def record_mapping(mapping, config_path, **kwargs):
        result = from_mapping(mapping, config_path, **kwargs)
        calls.append("from_mapping")
        return result

    def record_active(config, contract, issues):
        calls.append("_require_active_contract")
        return require_active(config, contract, issues)

    monkeypatch.setattr(SourceConfig, "from_mapping", staticmethod(record_mapping))
    monkeypatch.setattr(loader_module, "_require_active_contract", record_active)

    with pytest.raises(SourceConfigValidationError) as raised:
        load_registry(tmp_path)

    assert calls == ["from_mapping", "_require_active_contract"]
    assert [(issue.path, issue.message) for issue in raised.value.issues] == [
        (
            "schema.contract",
            "must reference a contract with status 'active' for an enabled source: "
            "the materializer writes only under a reviewed contract (order-19) (found 'draft')",
        )
    ]
    assert str(raised.value) == (
        f"Invalid source config: {source_path}\n"
        "- schema.contract: must reference a contract with status 'active' for an "
        "enabled source: the materializer writes only under a reviewed contract "
        "(order-19) (found 'draft')"
    )


@pytest.mark.parametrize("case", sorted(BROKEN_CASES))
def test_rendered_validation_error_is_unchanged(case: str):
    """Full-text comparison: message, field path and append order in one assertion."""
    mapping, expected = BROKEN_CASES[case]

    with pytest.raises(SourceConfigValidationError) as exc_info:
        SourceConfig.from_mapping(mapping, CONFIG_PATH)

    assert str(exc_info.value) == expected


def test_the_differential_covers_every_rule_the_policy_owns():
    """A table nobody extends stops testing the thing it was written for."""
    covered = " ".join(expected for _, expected in BROKEN_CASES.values())

    assert "public_access" in covered
    assert "must match source_type" in covered
    assert "federation_level" in covered
    assert "strategy_variant" in covered


# ── the injection seam is call-compatible ────────────────────────────────────


def test_from_mapping_accepts_a_policy_keyword():
    """Passing the default explicitly is indistinguishable from omitting it."""
    implicit = SourceConfig.from_mapping(_base_mapping(), CONFIG_PATH)
    explicit = SourceConfig.from_mapping(
        _base_mapping(), CONFIG_PATH, policy=DEFAULT_VALIDATION_POLICY
    )

    assert implicit == explicit


def test_policy_argument_is_keyword_only():
    """AC-1 rests on every pre-existing call site being untouched — pin that.

    A ``policy`` that could be passed positionally would let a third argument mean
    something new to code that never asked for it.
    """
    parameters = inspect.signature(SourceConfig.from_mapping).parameters

    assert parameters["policy"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["registry"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["policy"].default is DEFAULT_VALIDATION_POLICY
    assert parameters["registry"].default is STRATEGY_REGISTRY

    with pytest.raises(TypeError):
        SourceConfig.from_mapping(  # type: ignore[call-arg]
            _base_mapping(), CONFIG_PATH, DEFAULT_VALIDATION_POLICY
        )


def test_valid_config_still_round_trips():
    """A real checked-in source parses to the same object down to every field.

    Built from the fixture on disk rather than a hand-written literal, so the assertion
    tracks the config rather than a snapshot of what someone believed it said.
    """
    config_path = PROJECT_ROOT / "conf/sources/inep/inep.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    config = SourceConfig.from_mapping(data, config_path)
    explicit = SourceConfig.from_mapping(
        yaml.safe_load(config_path.read_text(encoding="utf-8")),
        config_path,
        policy=DEFAULT_VALIDATION_POLICY,
        registry=STRATEGY_REGISTRY,
    )

    assert config == explicit
    assert config.source_type == config.strategy
    assert config.federation_level == "federal"
    assert config.public_access is True


# ── whole-tree parity ────────────────────────────────────────────────────────

CHECKED_IN_SOURCE_IDS: tuple[str, ...] = (
    "dados_abertos_catalog__conjunto_dados__full_refresh",
    "dados_abertos_catalog__conjunto_dados_details__full_refresh",
    "federal_open_data_example",
    "ibge_agro_abacaxi_pronaf",
    "ibge_pib_brasil",
    "inep_censo_escolar_microdados",
    "receita_federal__cnpj__cnaes_full_refresh",
    "receita_federal__cnpj__empresas_full_refresh",
    "receita_federal__cnpj__empresas_incremental",
    "receita_federal__cnpj__estabelecimentos_full_refresh",
    "receita_federal__cnpj__estabelecimentos_incremental",
    "receita_federal__cnpj__motivos_full_refresh",
    "receita_federal__cnpj__municipios_full_refresh",
    "receita_federal__cnpj__naturezas_full_refresh",
    "receita_federal__cnpj__paises_full_refresh",
    "receita_federal__cnpj__qualificacoes_full_refresh",
    "receita_federal__cnpj__simples_full_refresh",
    "receita_federal__cnpj__simples_incremental",
    "receita_federal__cnpj__socios_full_refresh",
    "transparencia__contratos__contratos__full_refresh",
    "transparencia__emendas_parlamentares__documentos__full_refresh",
    "transparencia__emendas_parlamentares__emendas__full_refresh",
    "transparencia__gastos_cartoes__cartoes__full_refresh",
    "transparencia__gastos_cartoes__cartoes__incremental",
    "transparencia__licitacoes__licitacoes__full_refresh",
    "transparencia__licitacoes__modalidades__full_refresh",
    "transparencia__licitacoes__unidades_gestoras__full_refresh",
    "transparencia__orgaos__siafi__full_refresh",
    "transparencia__orgaos__siape__full_refresh",
    "transparencia__poder_executivo_federal__servidores__full_refresh",
    "transparencia__poder_executivo_federal__servidores_por_orgao__full_refresh",
    "transparencia__renuncias_fiscais__empresas_habilitadas__full_refresh",
    "transparencia__renuncias_fiscais__empresas_imunes_isentas__full_refresh",
    "transparencia__renuncias_fiscais__renuncias_valores__full_refresh",
)


def test_every_checked_in_source_still_validates():
    """The whole tree, pinned as a set rather than as a count.

    ``tests/unit/registry/test_registry_sweep.py`` already asserts the tree loads and is
    non-empty. This pins *which* sources come back, so a default policy that stopped
    rejecting something is as loud a failure as one that started rejecting something.
    """
    registry = load_registry(PROJECT_ROOT)

    loaded = tuple(sorted(source.source_id for source in registry.list_sources(enabled_only=False)))

    assert loaded == CHECKED_IN_SOURCE_IDS, (
        "the set of sources that validate under the default policy changed.\n"
        f"  no longer accepted: {sorted(set(CHECKED_IN_SOURCE_IDS) - set(loaded))}\n"
        f"  newly accepted:     {sorted(set(loaded) - set(CHECKED_IN_SOURCE_IDS))}\n"
        "Both directions are AC-1 breaks. If a source was deliberately added or removed "
        "from conf/sources, update this tuple — that edit is the review conversation."
    )


def test_config_version_hashes_are_unchanged():
    """Not applicable as a checked-in digest — and this pins *why*, so it stays that way."""
    config_path = PROJECT_ROOT / "conf/sources/inep/inep.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    strict = SourceConfig.from_mapping(data, config_path, policy=DEFAULT_VALIDATION_POLICY)

    assert compute_config_version(config_path) == sha256(
        config_path.read_bytes()
    ).hexdigest()
    assert compute_config_version(strict.config_path) == compute_config_version(config_path)
