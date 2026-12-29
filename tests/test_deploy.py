from llmsim.deploy.generator import gen_deploy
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
    assert "vllm serve" in plan.command

def test_vllm_context_data_parallel():
    fw = FrameworkConfig(framework='vllm', tp_size=4, dp_size=2, dcp_size=4)
    m = meta()
    m.num_key_value_heads = 1
    plan = gen_deploy('/models/m', m, fw)
    assert '--decode-context-parallel-size 4' in plan.command
    assert '--prefill-context-parallel-size' not in plan.command
    assert '--data-parallel-size 2' in plan.command
    assert 'world_size=4' in plan.notes
    assert 'total_cards=4' in plan.notes

def test_vllm_expert_parallel():
    fw = FrameworkConfig(framework="vllm", tp_size=8, ep_size=8)
    m = meta()
    m.num_attention_heads = m.num_experts = 8
    plan = gen_deploy("/models/m", m, fw)
    assert '--enable-expert-parallel' in plan.command


def test_sglang_dp_cp_ep():
    fw = FrameworkConfig(framework='sglang', tp_size=4, dcp_size=4, ep_size=4)
    m = meta()
    m.kv_lora_rank = 8
    m.num_experts = 4
    plan = gen_deploy('/models/m', m, fw)
    assert '--dp 1' in plan.command
    assert '--dcp-size 4' in plan.command
    assert '--ep 4' in plan.command
    assert '--cp-size' not in plan.command
    pcp = FrameworkConfig(framework='sglang', tp_size=4, pcp_size=2)
    assert '--enable-prefill-cp --attn-cp-size 2' in gen_deploy('model', m, pcp).command


def test_independent_sp_and_pcp_flags():
    import shlex, json
    m = meta()
    m.kv_lora_rank = 8
    m.num_hidden_layers = 2
    fw = FrameworkConfig(tp_size=2, pp_size=2, pcp_size=2, enable_sp=True, sp_min_tokens=128)
    args = shlex.split(gen_deploy('model', m, fw).command)
    assert '--prefill-context-parallel-size' in args and '--decode-context-parallel-size' not in args
    assert '--pipeline-parallel-size' in args
    assert json.loads(args[args.index('--compilation-config') + 1])['pass_config'] == {
        'enable_sp': True, 'sp_min_token_num': 128}
    fw = FrameworkConfig(framework='sglang', tp_size=2, enable_sp=True)
    assert '--enable-layernorm-sp' in gen_deploy('model', m, fw).command

def test_no_extra_flags_defaults():
    plan = gen_deploy("/models/m", meta(), FrameworkConfig())
    assert "--context-parallel-size" not in plan.command
    assert "--expert-parallel-size" not in plan.command
