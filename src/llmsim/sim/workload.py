"""模型推图与算子计时共用的首批 Prefill 和稳态 Decode 工作负载。"""
from math import ceil

from ..model.execution import ExecutionContext


def prefill_chunks(fw, tokens, cached=0, par=None):
    """产出 (全局查询长度, 平均可见 KV 长度, 次数)，尾块不含 PCP padding。"""
    chunk = fw.chunked_prefill
    par = par or fw.parallel_for(prefill=True)
    width = min(tokens, fw.batch.max_num_batched_tokens,
                max(1, chunk.chunk_size_tokens) if chunk.enabled else tokens)
    blocks, tail = divmod(tokens, width)
    if par.pp_size > 1 and chunk.enabled:
        # 流水线的瓶颈可随累计 KV 改变，不能先对各块取平均再求关键路径。
        for start in range(0, tokens, width):
            size = min(width, tokens - start)
            yield size, cached + start + size, 1
        return
    # Prefill 不使用 DCP；Decode 的历史 KV 分片在稳态 Decode step 中处理。
    # 非 PP 路径按各 Prefill 块的可见 KV 平均值估算，不把当前块再加一次。
    yield width, cached + ceil(width * blocks / 2), blocks
    if tail:
        yield tail, cached + blocks * width + tail, 1


def schedule(fw, infer, calib) -> list[ExecutionContext]:
    b = fw.batch
    p_len, p_requests = infer.resolve(fw, prefill=True)
    d_len, d_requests = infer.resolve(fw, prefill=False)
    system = max(0, fw.sampling.system_tokens)
    full = p_len + system + max(0, fw.sampling.reasoning_tokens)
    effective = full
    if fw.prefix_caching.enabled:
        save = calib.get('prefix_caching', {}).get('save_ratio', 0.9)
        effective = max(1, int(full * (1 - fw.prefix_caching.prefix_hit_ratio * save)))
    prefill_par = fw.parallel_for(prefill=True)
    decode_par = fw.parallel_for(prefill=False)
    chunks = list(prefill_chunks(fw, effective, full - effective, prefill_par))
    batch = min(ceil(p_requests / prefill_par.dp_size), b.max_num_seqs, b.max_num_batched_tokens // chunks[0][0])
    # ExecutionContext.seq 是进入模型局部区间前的普通 GEMM 长度。
    steps = [ExecutionContext.create(prefill_par, prefill=True, batch=batch, width=width, kv=kv, repeats=repeats,
                         pool_batch=prefill_par.expert_pool_batch(batch, p_requests)) for width, kv, repeats in chunks]
    active = min(ceil(d_requests / decode_par.dp_size), b.max_num_seqs, b.max_num_batched_tokens)
    kv = max(1, d_len + system + infer.output_tokens // 2)
    steps.append(ExecutionContext.create(decode_par, prefill=False, batch=active, width=1, kv=kv,
                             pool_batch=decode_par.expert_pool_batch(active, d_requests)))
    return steps
