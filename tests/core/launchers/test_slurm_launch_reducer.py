"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

from omegaconf import OmegaConf

from fairchem.core.launchers import slurm_launch
from fairchem.core.launchers.api import DeviceType


class _FakeExecutor:
    instances: ClassVar[list] = []

    def __init__(self, folder, slurm_max_num_timeout):
        self.params = {}
        self.submissions = []
        _FakeExecutor.instances.append(self)

    def update_parameters(self, **kwargs):
        self.params.update(kwargs)

    def submit(self, *args):
        self.submissions.append(dict(self.params))
        return SimpleNamespace(job_id=f"{100 + len(self.submissions)}")


def test_reducer_keeps_run_additional_parameters(monkeypatch, tmp_path):
    monkeypatch.setattr(slurm_launch, "AutoExecutor", _FakeExecutor)
    cfg = OmegaConf.create(
        {
            "job": {
                "run_name": "bench",
                "timestamp_id": "x",
                "device_type": DeviceType.CUDA,
                "metadata": {"log_dir": str(tmp_path)},
                "scheduler": {
                    "ranks_per_node": 1,
                    "num_nodes": 1,
                    "num_array_jobs": 1,
                    "slurm": {
                        "mem_gb": 48,
                        "timeout_hr": 1,
                        "partition": None,
                        "cpus_per_task": 32,
                        "qos": "shared",
                        "account": "acct",
                        "additional_parameters": {"constraint": "gpu"},
                    },
                },
            },
            "reducer": {"_target_": "dummy"},
        }
    )

    slurm_launch.slurm_launch(cfg, str(tmp_path))

    run, reducer = _FakeExecutor.instances[-1].submissions
    assert run["slurm_additional_parameters"] == {"constraint": "gpu"}
    assert reducer["slurm_additional_parameters"] == {
        "constraint": "gpu",
        "kill-on-invalid-dep": "yes",
    }
    assert reducer["slurm_dependency"] == "afterok:101"
