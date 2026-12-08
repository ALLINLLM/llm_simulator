from llmsim.model.stats import WeightComponent, WeightStats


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


def test_expert_share_splits_bytes():
    import pytest
    s = WeightStats.build(comps(), mtp_names=("mtp",), embed_params=1000)
    expert, non_expert = s.expert_share(None)
    assert expert == pytest.approx(20016.0)          # "experts" component bytes
    assert non_expert == pytest.approx(2000 + 10000 + 1800)  # embed+mla+mtp bytes
    e2, n2 = s.expert_share("fp8")                   # bf16 组件跟随后台 quant
    assert e2 == pytest.approx(20016.0)              # fp8 组件 dtype 权威（spec 4.2）
    assert n2 == pytest.approx(2000 + 5000 + 900)
