"""Physical cores from the sysfs sibling lists, not from the affinity mask alone."""

import os

from xsvs.cpu import physical_cores


def topology(tmp_path, siblings):
    for cpu, text in siblings.items():
        d = tmp_path / f"cpu{cpu}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(text + "\n")
    return tmp_path


def test_hyperthread_siblings_count_once(tmp_path, monkeypatch):
    root = topology(tmp_path, {0: "0,4", 1: "1,5", 4: "0,4", 5: "1,5", 2: "2,6"})
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5, 2})
    assert physical_cores(root) == 3


def test_only_cpus_in_the_affinity_mask_count(tmp_path, monkeypatch):
    root = topology(tmp_path, {0: "0,4", 1: "1,5", 4: "0,4", 5: "1,5"})
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 4})
    assert physical_cores(root) == 1


def test_unreadable_topology_gives_none(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    assert physical_cores(tmp_path) is None
