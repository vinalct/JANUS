from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from janus.checkpoints import CheckpointStore
from janus.models import ExecutionPlan
from janus.strategies.files import DiscoveredFile, FileDiscoveryError, FileHook

HOOK_ID = "receita_federal.cnpj_monthly_release"
RELEASE_FOLDER_PATTERN = re.compile(r"/(\d{4}-(?:0[1-9]|1[0-2]))/[^/]+$")


class CnpjMonthlyReleaseHook(FileHook):
    """Load the CNPJ share one monthly release per run, oldest first.

    Every release reuses the same filenames, so the month exists only in the folder name.
    A release is a full snapshot: two of them in one merge batch would repeat every key with
    nothing in the rows to say which is newer, so each run takes only the next release after
    the checkpoint.
    """

    def discovered_files(
        self,
        plan: ExecutionPlan,
        files: Sequence[DiscoveredFile],
    ) -> Sequence[DiscoveredFile]:
        releases: dict[str, list[DiscoveredFile]] = {}
        for file in files:
            month = _release_month(file)
            releases.setdefault(month, []).append(replace(file, version=month))
        if not releases:
            return ()

        checkpoint = CheckpointStore().load(plan)
        loaded = checkpoint.checkpoint_value if checkpoint is not None else ""
        pending = sorted(month for month in releases if month > loaded)
        if not pending:
            raise FileDiscoveryError(
                f"No CNPJ release newer than the checkpoint {loaded}; "
                f"the newest one matching remote_file_pattern is {max(releases)}"
            )
        return tuple(releases[pending[0]])


def _release_month(file: DiscoveredFile) -> str:
    match = RELEASE_FOLDER_PATTERN.search(file.location)
    if match is None:
        raise FileDiscoveryError(
            f"CNPJ file {file.filename!r} is not inside a YYYY-MM release folder"
        )
    return match.group(1)


__all__ = ["HOOK_ID", "CnpjMonthlyReleaseHook"]
