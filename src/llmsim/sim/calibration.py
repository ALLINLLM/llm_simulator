"""解析估算和逐算子计时共享的硬件与调度假设，不依赖报表或显存计算。"""
from ..backends import GPUSpec
from ..config import SimConfig


def utilization(sc: SimConfig, gpu: GPUSpec) -> float:
    """设备显示名优先于框架与通用标定，最后应用 PP 段内算力折扣。"""
    device, policy = sc.hardware.calibration, sc.calibration
    framework = policy.get('framework_utilization', {})
    base = float(device.per_backend.get(gpu.name, framework.get(sc.framework.framework, device.compute_utilization)))
    if sc.framework.pp_size > 1:
        base *= float(policy.get('pp', {}).get('util_penalty', 0.9))
    if not 0 < base <= 1:
        raise ValueError('计算利用率必须在 (0, 1] 内')
    return base


def decode_speedup(fw, calib):
    spec = fw.spec_decode
    if not spec.enabled:
        return 1.0
    limit = float(calib.get('spec_decode', {}).get('max_speedup', 3.0))
    return max(1.0, min(limit, spec.draft_hit_rate * spec.num_spec_tokens))


def cpu_step_seconds(cpu, batch):
    return cpu.sched_step_seconds() + cpu.per_token_cpu_seconds() * batch
