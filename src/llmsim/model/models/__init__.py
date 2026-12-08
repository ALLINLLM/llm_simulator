from __future__ import annotations

from ..registry import _model_registry, register_model
from .base import ArchProfile
from .generic import GenericProfile


def _register_defaults() -> None:
    """Register profile families idempotently (module import + re-import safe)."""
    if _model_registry._models:
        return
    from .deepseek import V3Profile, V32Profile, V4Profile, V41Profile
    from .generic import GLMProfile
    register_model(r"deepseek[_-]?v32.*", V32Profile, family="deepseek_v32")
    register_model(r"deepseek[_-]?v41.*", V41Profile, family="deepseek_v41")
    register_model(r"deepseek[_-]?v4.*", V4Profile, family="deepseek_v4")
    register_model(r"deepseek[_-]?(v3|r1|r1_flash).*", V3Profile, family="deepseek_v3")
    register_model(r"glm[_-]?5.*", GLMProfile, family="glm5")
    register_model(r".*", GenericProfile, family="generic")


_register_defaults()


def get_profile(config: dict) -> ArchProfile:
    model_type = str(config.get("model_type") or "").lower()
    arch = str((config.get("architectures") or [""])[0]).lower()
    prof = _model_registry.profile_for(model_type, arch)
    return prof or GenericProfile
