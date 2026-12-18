from llmsim.deploy.generator import gen_deploy, deploy_plan_to_text
from llmsim.config.config import FrameworkConfig, ChunkedPrefillConfig, SpecDecodeConfig
from llmsim.model.metadata import ModelMeta

def meta():
    return ModelMeta(architecture="SForCausalLM", model_type="s",
                     num_hidden_layers=1, hidden_size=64, num_attention_heads=4,
                     num_key_value_heads=4, head_dim=16, intermediate_size=256,
                     vocab_size=1000, max_position_embeddings=512)

def test_vllm_command_contains_flags():
    fw = FrameworkConfig(framework="vllm", tp_size=2,
                         chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=1024))
    plan = gen_deploy("/models/m", meta(), fw)
    assert plan.command.startswith("vllm serve")
    assert "--tensor-parallel-size 2" in plan.command
    assert "--enable-chunked-prefill" in plan.command
    assert "--max-num-batched-tokens 1024" in plan.command
    assert "max-num-seqs 64" in plan.command

def test_sglang_command_contains_flags():
    fw = FrameworkConfig(framework="sglang", tp_size=4,
                         chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=512))
    plan = gen_deploy("/models/m", meta(), fw)
    assert plan.command.startswith("python -m sglang.launch_server")
    assert "--tp 4" in plan.command
    assert "--chunked-prefill-size 512" in plan.command

def test_spec_decode_flag():
    fw = FrameworkConfig(framework="vllm",
                         spec_decode=SpecDecodeConfig(enabled=True, num_spec_tokens=5))
    plan = gen_deploy("/models/m", meta(), fw)
    assert "speculative-config" in plan.command

def test_plan_notes_and_text():
    plan = gen_deploy("/models/m", meta(), FrameworkConfig())
    assert isinstance(plan.notes, list)
    assert "vllm serve" in deploy_plan_to_text(plan)

def test_vllm_context_data_parallel():
    fw = FrameworkConfig(framework="vllm", tp_size=8, dp_size=2, cp_size=4, cp_mode="dcp")
    plan = gen_deploy("/models/m", meta(), fw)
    assert "--context-parallel-size 4" in plan.command
    assert "--data-parallel-size 2" in plan.command
    assert any("world_size=32" in n for n in plan.notes)       # tp*cp（pp=1）
    # DP 是整模型副本，不计入 total_cards（config.py ParallelConfig 权威口径）
    assert any("total_cards=32" in n for n in plan.notes)      # world * pp

def test_vllm_expert_parallel():
    fw = FrameworkConfig(framework="vllm", tp_size=8, ep_size=8)
    plan = gen_deploy("/models/m", meta(), fw)
    assert "--expert-parallel-size 8" in plan.command

def test_sglang_dp_cp_ep():
    fw = FrameworkConfig(framework="sglang", tp_size=8, cp_size=4, cp_mode="dcp", ep_size=32)
    plan = gen_deploy("/models/m", meta(), fw)
    assert "--dp 1" in plan.command
    assert "--cp-size 4" in plan.command
    assert "--ep 32" in plan.command

def test_no_extra_flags_defaults():
    plan = gen_deploy("/models/m", meta(), FrameworkConfig())
    assert "--context-parallel-size" not in plan.command
    assert "--expert-parallel-size" not in plan.command
