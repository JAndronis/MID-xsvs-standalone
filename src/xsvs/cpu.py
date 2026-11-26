"""Worker counts that follow physical cores."""

from __future__ import annotations

import os
from pathlib import Path

#: Linux sysfs CPU topology.
CPU_TOPOLOGY_ROOT = Path("/sys/devices/system/cpu")


def physical_cores(root: Path = CPU_TOPOLOGY_ROOT) -> int | None:
    """Physical cores in this process's affinity mask, or None where unknown.

    ``os.sched_getaffinity`` alone would count hyperthreads.
    """
    if not hasattr(os, "sched_getaffinity"):
        return None
    groups: set[str] = set()
    for cpu in os.sched_getaffinity(0):
        try:
            siblings = (root / f"cpu{cpu}/topology/thread_siblings_list").read_text()
        except OSError:
            return None
        groups.add(siblings.strip())
    return len(groups) or None
