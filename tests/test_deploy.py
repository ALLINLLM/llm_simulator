from llmsim.deploy.generator import gen_deploy, deploy_plan_to_text
from llmsim.sim.config import FrameworkConfig, ChunkedPrefillConfig, SpecDecodeConfig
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
