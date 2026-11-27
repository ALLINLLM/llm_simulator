from __future__ import annotations

from .infershape import ValidationIssue
from ..util.io import OptionalDependencyError


def trace_model_shapes(meta, model_path: str) -> dict[str, tuple] | None:
    """Best effort: load local model with torch, dummy fwd, capture module output shapes.
    Returns {module_name: (dims...)}; any failure returns None."""
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM as _AM  # type: ignore
    except ImportError as e:
        raise OptionalDependencyError(
            "torch/transformers not installed for trace; install [trace]") from e
    try:
        model = _AM.from_pretrained(model_path, torch_dtype="auto")
        captured: dict[str, tuple] = {}

        def make_hook(name):
            def hook(_mod, _inp, out):
                if hasattr(out, "shape"):
                    captured[name] = tuple(out.shape)
            return hook

        hooks = []
        for mod_name, mod in model.named_modules():
            hooks.append(mod.register_forward_hook(make_hook(mod_name)))
        dummy = torch.ones((1, 8), dtype=torch.long)
        with torch.no_grad():
            model(dummy)
        for h in hooks:
            h.remove()
        return captured
    except Exception:  # noqa: BLE001
        return None


def compare_with_trace(graph, traced, issues) -> list[ValidationIssue]:
    if graph is None or traced is None or not hasattr(graph, "operators"):
        return []
    out: list[ValidationIssue] = []
    norm = {"embedding": "embed_tokens", "lm_head": "lm_head", "softmax": "lm_head"}
    for op in graph.operators:
        want = norm.get(op.op_type, op.op_type)
        matched = any(want in key or key.endswith(want) for key in traced)
        if not matched:
            out.append(ValidationIssue("info", op.name,
                       f"no trace module matched '{want}'"))
    return out
