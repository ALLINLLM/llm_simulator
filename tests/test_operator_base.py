import pytest

from llmsim.model.operators import (
    create_operator, OperatorSpec,
    MatmulOperator, BmmOperator, AttentionOp, MoEOp, NormOp, ActivationOp, IoOp,
)


def test_op_type_property_and_alias_removed():
    o = create_operator("layer0_qkv", "matmul", inputs=["x_pre"], outputs=["qkv"],
                        attrs={"op_type": "qkv_proj"}, layer="layer0")
    assert isinstance(o, OperatorSpec)
    assert o.op_type == "qkv_proj" and o.ops_dtype == "matmul"
    import llmsim.model.operators as ops_pkg
    assert not hasattr(ops_pkg, "Operator")
    import llmsim.model.operators.base_operator as bo
    assert not hasattr(bo, "register_op")


def test_op_type_falls_back_to_ops_dtype():
    assert create_operator("x", "activation", ["a"], ["b"]).op_type == "activation"


def test_factory_unknown_category_raises(monkeypatch):
    from llmsim.model.operators import base_operator as bo
    o = create_operator("x", "no_such_op")           # unknown kernel → graceful IoOp
    assert isinstance(o, IoOp)
    assert o.op_type == "no_such_op"                 # raw kernel kept for IoOp dispatch
    monkeypatch.delitem(bo._op_registry._ops, "io", raising=False)
    with pytest.raises(ValueError):
        create_operator("y", "no_such_op")           # category missing → ValueError


def test_default_memory_is_read_write_traffic():
    o = create_operator("s", "activation", ["a"], ["b"])
    assert o.infer_memory([[2, 64, 128]], ["bf16"], [[2, 64, 128]], ["bf16"]) \
        == 2 * 64 * 128 * 2.0 * 2


def test_matmul_memory_reads_inputs_and_outputs_only():
    """matmul 访存 = 读入 + 写出；权重作为输入张量按 dtype 计入（不再叠加
    attrs 权重流量，避免双计）。"""
    o = create_operator("m", "matmul", ["a"], ["b"],
                        attrs={"weight_dims": [128, 64], "weight_dtype": "fp8"})
    assert o.infer_memory([[2, 64, 128]], ["bf16"], [[2, 64, 64]], ["bf16"]) \
        == 2 * 64 * 128 * 2.0 + 2 * 64 * 64 * 2.0


def test_abstract_methods_raise_on_base():
    with pytest.raises(TypeError):
        OperatorSpec("x", "matmul")
