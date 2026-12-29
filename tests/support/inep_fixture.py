"""INEP school-census CSV fixtures with the published file's own header.

The header is read from the sample fixture, which carries the 426 columns of
``microdados_ed_basica_2024.csv`` in file order. Rows name only the columns a test cares
about; every other column is left empty, as INEP does for a value that does not apply.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

INEP_SAMPLE_CSV = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "inep"
    / "microdados_ed_basica_2024_sample.csv"
)
INEP_COLUMNS: tuple[str, ...] = tuple(
    INEP_SAMPLE_CSV.read_text(encoding="utf-8").splitlines()[0].split(";")
)


def inep_csv(rows: Iterable[Mapping[str, str]]) -> str:
    """Render ``rows`` under the published header, refusing a column INEP does not publish."""
    lines = [";".join(INEP_COLUMNS)]
    for row in rows:
        unknown = sorted(set(row) - set(INEP_COLUMNS))
        if unknown:
            raise ValueError(f"columns absent from the INEP header: {unknown}")
        lines.append(";".join(row.get(column, "") for column in INEP_COLUMNS))
    return "\n".join(lines) + "\n"
