"""
llm_admin.py — LLM配置管理
============================
管理员面板中的LLM模式切换、API Key设置、本地模型路径
"""

import yaml
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_LLM_CFG = _ROOT / "config" / "llm_config.yaml"

_LOCAL_PROVIDERS = ["local_ollama", "local_vllm", "local_llamacpp"]
_CLOUD_PROVIDERS = ["deepseek", "qwen", "claude", "chatgpt"]


def load_cfg() -> dict:
    if _LLM_CFG.exists():
        with _LLM_CFG.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def save_cfg(cfg: dict):
    _LLM_CFG.parent.mkdir(parents=True, exist_ok=True)
    with _LLM_CFG.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    # 通知llm_helper重新加载
    try:
        from pipeline import llm_helper
        llm_helper.reload_llm_config()
    except Exception:
        pass


def public_summary() -> dict:
    """返回前端可展示的LLM状态摘要（隐藏API Key）"""
    cfg = load_cfg()
    providers = cfg.get("providers", {})
    local_models = cfg.get("local_models", {})
    settings = cfg.get("settings", {})
    active = cfg.get("active_providers", [])

    if not settings.get("enable_llm", True):
        mode = "disabled"
    elif len(active) == 1:
        mode = "single"
    elif active and all(p in _LOCAL_PROVIDERS for p in active):
        mode = "local_only"
    elif active and all(p in _CLOUD_PROVIDERS for p in active):
        mode = "cloud_only"
    else:
        mode = "auto"

    cloud_items = []
    for name in _CLOUD_PROVIDERS:
        p = providers.get(name) or {}
        cloud_items.append({
            "name": name,
            "model": p.get("model", ""),
            "has_api_key": bool(p.get("api_key", "")),
            "active": name in active,
        })

    local_items = []
    for name in _LOCAL_PROVIDERS:
        m = local_models.get(name) or {}
        local_items.append({
            "name": name,
            "model": m.get("model", ""),
            "base_url": m.get("base_url", ""),
            "active": name in active,
        })

    return {
        "mode": mode,
        "active_providers": active,
        "cloud_providers": cloud_items,
        "local_models": local_items,
        "settings": {
            "enable_llm": settings.get("enable_llm", True),
            "fallback_chain": settings.get("fallback_chain", True),
            "local_model_weights_dir": settings.get("local_model_weights_dir", ""),
        },
        "all_provider_names": _LOCAL_PROVIDERS + _CLOUD_PROVIDERS,
    }


def apply_mode(mode: str, single_provider: str = ""):
    """切换LLM调用模式"""
    cfg = load_cfg()
    providers = cfg.get("providers", {})
    local_models = cfg.get("local_models", {})
    settings = cfg.setdefault("settings", {})

    if mode == "disabled":
        settings["enable_llm"] = False
        save_cfg(cfg)
        return

    settings["enable_llm"] = True
    if mode == "auto":
        ordered = _LOCAL_PROVIDERS + _CLOUD_PROVIDERS
        cfg["active_providers"] = [p for p in ordered if p in providers or p in local_models]
    elif mode == "local_only":
        cfg["active_providers"] = [p for p in _LOCAL_PROVIDERS if p in local_models]
    elif mode == "cloud_only":
        cfg["active_providers"] = [p for p in _CLOUD_PROVIDERS if p in providers]
    elif mode == "single":
        if not single_provider:
            raise ValueError("single 模式需要指定 provider")
        if single_provider not in providers and single_provider not in local_models:
            raise ValueError(f"provider 不存在: {single_provider}")
        cfg["active_providers"] = [single_provider]
    else:
        raise ValueError(f"不支持的调用方式: {mode}")

    if not cfg.get("active_providers"):
        raise ValueError("当前模式下没有可用provider")

    save_cfg(cfg)


def set_api_key(provider_name: str, api_key: str):
    """设置云端provider的API Key"""
    provider_name = (provider_name or "").strip()
    if provider_name not in _CLOUD_PROVIDERS:
        raise ValueError("仅支持: " + "/".join(_CLOUD_PROVIDERS))
    cfg = load_cfg()
    providers = cfg.setdefault("providers", {})
    if provider_name not in providers:
        providers[provider_name] = {}
    providers[provider_name]["api_key"] = api_key.strip()
    save_cfg(cfg)


def set_weights_dir(weights_dir: str):
    """设置本地模型权重目录"""
    d = (weights_dir or "").strip()
    if not d:
        raise ValueError("目录不能为空")
    cfg = load_cfg()
    cfg.setdefault("settings", {})["local_model_weights_dir"] = d
    save_cfg(cfg)
