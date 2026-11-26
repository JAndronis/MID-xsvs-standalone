"""Worker counts that follow physical cores."""

from __future__ import annotations

import os
from pathlib import Path

#: Linux CPU topology, where a core's hyperthread siblings are listed.
CPU_TOPOLOGY_ROOT = Path("/sys/devices/system/cpu")


def physical_cores(root: Path = CPU_TOPOLOGY_ROOT) -> int | None:
    """Physical cores available to this process, or None where they cannot be read.

    Counts distinct hyperthread-sibling groups over the CPUs in the process's
    affinity mask. ``os.sched_getaffinity`` alone counts hyperthreads, which would
    silently double the worker count of a decompression-bound job.

    :param root: the sysfs CPU topology root; tests point it at a fixture.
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
