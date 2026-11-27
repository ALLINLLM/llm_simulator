from llmsim.sim.memory import compute_memory, load_calibration
from llmsim.sim.config import FrameworkConfig, BatchConfig, ChunkedPrefillConfig
from llmsim.model.metadata import ModelMeta
from llmsim.backends import get_gpu

def meta():
    m = ModelMeta(architecture="ZForCausalLM", model_type="z",
                  num_hidden_layers=4, hidden_size=256, num_attention_heads=8,
                  num_key_value_heads=4, head_dim=32, intermediate_size=1024,
                  vocab_size=2000, max_position_embeddings=512, dtype="bf16")
    m.n_params = 100_000
    return m

def test_weights_scale():
    mem = compute_memory(meta(), FrameworkConfig(), get_gpu("h200"))
    assert mem.weights_gb > 0
    assert mem.kv_cache_gb > 0

def test_tp_splits_weights():
    mem1 = compute_memory(meta(), FrameworkConfig(tp_size=1), get_gpu("h200"))
    mem4 = compute_memory(meta(), FrameworkConfig(tp_size=4), get_gpu("h200"))
    assert mem4.weights_gb < mem1.weights_gb
    assert mem4.kv_cache_gb < mem1.kv_cache_gb

def test_chunked_reduces_activation():
    a = compute_memory(meta(), FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(enabled=False)),
                       get_gpu("h200"))
    b = compute_memory(meta(), FrameworkConfig(chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=256)),
                       get_gpu("h200"))
    assert b.activation_gb < a.activation_gb

def test_cards_needed():
    m = meta()
    fw = FrameworkConfig(batch=BatchConfig(max_num_seqs=4, num_requests=4),
                         chunked_prefill=ChunkedPrefillConfig(enabled=True, chunk_size_tokens=128))
    mem = compute_memory(m, fw, get_gpu("h200"))
    assert mem.fits_single is True
    assert mem.cards_needed == 1

def test_pp_splits_memory():
    a = compute_memory(meta(), FrameworkConfig(pp_size=1), get_gpu("h200"))
    b = compute_memory(meta(), FrameworkConfig(pp_size=2), get_gpu("h200"))
    assert b.weights_gb < a.weights_gb
    assert b.kv_cache_gb < a.kv_cache_gb
    assert b.cards_needed >= a.cards_needed

def test_calibration_loads():
    c = load_calibration()
    assert "utilization" in c and "dtype_bytes" in c
