import sys
from types import SimpleNamespace

from policy.memprobe import CHUNK_BYTES, GIB, MemProbePolicy


def test_memprobe_default_allocates_and_touches_bounded_buffers(monkeypatch, capsys):
    gpu, cpu, filled = [], [], []
    monkeypatch.delenv("RC_MEMPROBE_GIB", raising=False)
    monkeypatch.setitem(
        sys.modules, "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, synchronize=lambda: None),
            uint8="uint8",
            empty=lambda size, **_: gpu.append(size) or SimpleNamespace(fill_=lambda value: filled.append(value) or size),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "numpy",
        SimpleNamespace(uint8="uint8", ones=lambda size, **_: cpu.append(size) or size),
    )
    policy = MemProbePolicy()
    policy.load()
    assert sum(gpu) == 50 * GIB
    assert sum(cpu) == 10 * GIB
    assert max(gpu + cpu) == CHUNK_BYTES
    assert filled == [1] * len(gpu)
    assert policy._gpu_buffers == gpu and policy._cpu_buffers == cpu
    assert "allocated 60 GiB: GPU 50.00 GiB, CPU 10.00 GiB" in capsys.readouterr().out


def test_memprobe_holds():
    assert MemProbePolicy().act({}) == {"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0}
