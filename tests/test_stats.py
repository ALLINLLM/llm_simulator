import pytest

from llmsim.model.statistics import WeightComponent, WeightStats


def comps():
    return [
        WeightComponent("embed", 1000, "bf16", 2000.0, active_params=1000, fixed_dtype=True),
        WeightComponent("mla", 5000, "bf16", 10000.0, active_params=5000),
        WeightComponent("experts", 20000, "fp8", 20016.0, scale_bytes=16.0, active_params=2000),
        WeightComponent("mtp", 900, "bf16", 1800.0, active_params=0),
    ]


def test_active_components_built():
    s = WeightStats.build(comps(), mtp_names=("mtp",), embed_params=1000)
    names = {c["name"] for c in s.active_components}
    assert names == {"embed", "mla", "experts"}
    mla = next(c for c in s.active_components if c["name"] == "mla")
    assert mla["active_params"] == 5000 and mla["params"] == 5000
    total_active = sum(c["active_params"] for c in s.active_components)
    assert total_active == s.active_incl_embed
    assert all(0.0 <= c["frac"] <= 1.0 for c in s.active_components)
    assert abs(sum(c["frac"] for c in s.active_components) - 1.0) < 1e-9
    assert s.active_breakdown["experts"]["active_params"] == 2000


def test_active_components_excludes_zero():
    s = WeightStats.build(comps(), mtp_names=("mtp",), embed_params=1000)
    assert "mtp" not in {c["name"] for c in s.active_components}


def test_bytes_with_quant_dtype_authority():
    """bytes_with_quant：dtype 权威组件（fixed_dtype / 显式配置 / 非 bf16）保持
    自身 dtype，仅默认 bf16 回退组件跟随运行时 quant 重算（spec 4.2）。"""
    s = WeightStats.build(comps(), mtp_names=("mtp",), embed_params=1000)
    # bf16 基线：等于组件 bytes 直接求和
    assert s.bytes_with_quant("bf16") == pytest.approx(s.total_bytes)
    # fp8："experts" 组件 dtype 权威（非 bf16，保持 20000*1+16）；
    # embed fixed_dtype=True 保持 bf16（2000）；mla/mtp 为 bf16 回退跟随 fp8
    assert s.bytes_with_quant("fp8") == pytest.approx(2000 + 5000 + 20016 + 900)
    # int4：mla→5000*0.5、mtp→900*0.5，权威组件不变
    assert s.bytes_with_quant("int4") == pytest.approx(2000 + 2500 + 20016 + 450)
    # scale_bytes 独立累计，不随 quant 变化
    assert s.scale_overhead_bytes == pytest.approx(16.0)
