"""
llm_helper.py — 多源LLM集成 + 抗AI检测
=========================================
支持的云端API:
  - Claude (Anthropic)
  - DeepSeek
  - Qwen (通义千问 / DashScope)
  - ChatGPT (OpenAI)

支持的本地模型:
  - Ollama (推荐, 零配置)
  - vLLM (高性能推理)
  - llama.cpp server (轻量)

调用逻辑:
  按 config/llm_config.yaml 中 active_providers 顺序依次尝试，
  第一个成功即返回。全部失败则返回None (fallback到规则引擎)。

抗AI检测:
  所有LLM输出和模板文本都经过 humanize_patent_text() 处理，
  移除AI指纹词、调整句式节奏、添加专利文体质感。
"""

import re, os, json, random, yaml, time
from pathlib import Path
from typing import Optional, Dict, Any

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
_LLM_CFG_CACHE = None
_CALL_LOG = []  # 调用日志


# ╔══════════════════════════════════════════════════╗
# ║  1. 配置加载                                      ║
# ╚══════════════════════════════════════════════════╝

def _load_llm_config() -> dict:
    global _LLM_CFG_CACHE
    if _LLM_CFG_CACHE is not None:
        return _LLM_CFG_CACHE
    p = _CONFIG_DIR / "llm_config.yaml"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            _LLM_CFG_CACHE = yaml.safe_load(f) or {}
    else:
        _LLM_CFG_CACHE = {}
    return _LLM_CFG_CACHE


def reload_llm_config() -> dict:
    """清空缓存并重新加载LLM配置。"""
    global _LLM_CFG_CACHE
    _LLM_CFG_CACHE = None
    return _load_llm_config()


def _get_api_key(provider_cfg: dict, provider_name: str) -> str:
    """获取API key: 配置文件 > 环境变量"""
    key = provider_cfg.get("api_key", "")
    if key:
        return key
    # 环境变量映射
    env_map = {
        "claude": "ANTHROPIC_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "qwen": "DASHSCOPE_API_KEY",
        "chatgpt": "OPENAI_API_KEY",
    }
    env_var = env_map.get(provider_name, "")
    return os.environ.get(env_var, "")


# ╔══════════════════════════════════════════════════╗
# ║  2. 统一HTTP调用层                                 ║
# ╚══════════════════════════════════════════════════╝

def _http_post(url: str, body: bytes, headers: dict, timeout: int = 30) -> Optional[dict]:
    """底层HTTP POST，返回JSON dict或None"""
    import urllib.request, urllib.error
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


# ╔══════════════════════════════════════════════════╗
# ║  3. 各Provider的请求构造 + 响应解析                 ║
# ╚══════════════════════════════════════════════════╝

def _build_claude_request(cfg: dict, prompt: str, system: str) -> tuple:
    """Claude API (独立格式)"""
    api_key = _get_api_key(cfg, "claude")
    if not api_key:
        return None, None, None
    body = json.dumps({
        "model": cfg.get("model", "claude-sonnet-4-20250514"),
        "max_tokens": cfg.get("max_tokens", 2000),
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    return cfg.get("base_url", "https://api.anthropic.com/v1/messages"), body, headers


def _parse_claude_response(data: dict) -> Optional[str]:
    if not data or "content" not in data:
        return None
    return "".join(c.get("text", "") for c in data["content"]) or None


def _build_openai_request(cfg: dict, prompt: str, system: str, provider_name: str) -> tuple:
    """OpenAI兼容格式 (DeepSeek/Qwen/ChatGPT/vLLM/llama.cpp)"""
    api_key = _get_api_key(cfg, provider_name)
    # 本地模型不需要api_key
    is_local = provider_name.startswith("local_")
    if not api_key and not is_local:
        return None, None, None

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body = json.dumps({
        "model": cfg.get("model", ""),
        "max_tokens": cfg.get("max_tokens", 2000),
        "messages": messages,
    }).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    return cfg.get("base_url", ""), body, headers


def _build_ollama_request(cfg: dict, prompt: str, system: str) -> tuple:
    """Ollama API格式"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    body = json.dumps({
        "model": cfg.get("model", "qwen2.5:14b"),
        "messages": messages,
        "stream": False,
    }).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    return cfg.get("base_url", "http://localhost:11434/api/chat"), body, headers


def _parse_openai_response(data: dict) -> Optional[str]:
    if not data:
        return None
    choices = data.get("choices", [])
    if choices:
        return choices[0].get("message", {}).get("content") or None
    return None


def _parse_ollama_response(data: dict) -> Optional[str]:
    if not data:
        return None
    msg = data.get("message", {})
    return msg.get("content") or None


# ╔══════════════════════════════════════════════════╗
# ║  4. 统一调用接口                                   ║
# ╚══════════════════════════════════════════════════╝

def _call_provider(provider_name: str, prompt: str, system: str, cfg: dict) -> Optional[str]:
    """调用单个provider，返回文本或None"""
    fmt = cfg.get("body_format", "openai")
    timeout = cfg.get("timeout", 30)

    if fmt == "claude":
        url, body, headers = _build_claude_request(cfg, prompt, system)
        parse_fn = _parse_claude_response
    elif fmt == "ollama":
        url, body, headers = _build_ollama_request(cfg, prompt, system)
        parse_fn = _parse_ollama_response
    else:  # openai compatible
        url, body, headers = _build_openai_request(cfg, prompt, system, provider_name)
        parse_fn = _parse_openai_response

    if not url or body is None:
        return None

    data = _http_post(url, body, headers, timeout)
    return parse_fn(data)


def call_llm(prompt: str, system: str = "", max_tokens: int = 2000) -> Optional[str]:
    """
    统一LLM调用入口。
    按 llm_config.yaml 的 active_providers 顺序尝试，
    第一个成功即返回。全部失败返回None。
    """
    cfg = _load_llm_config()
    settings = cfg.get("settings", {})

    if not settings.get("enable_llm", True):
        return None

    active = cfg.get("active_providers", [])
    providers = cfg.get("providers", {})
    local_models = cfg.get("local_models", {})
    fallback = settings.get("fallback_chain", True)
    max_retries = settings.get("max_retries", 1)
    log_calls = settings.get("log_calls", False)

    for pname in active:
        # 查找provider配置 (先查云端，再查本地)
        pcfg = providers.get(pname) or local_models.get(pname)
        if not pcfg:
            continue

        # 覆盖max_tokens
        pcfg_copy = {**pcfg, "max_tokens": max_tokens}

        for attempt in range(max_retries):
            t0 = time.time()
            result = _call_provider(pname, prompt, system, pcfg_copy)
            elapsed = time.time() - t0

            if log_calls:
                _CALL_LOG.append({
                    "provider": pname,
                    "model": pcfg.get("model", "?"),
                    "success": result is not None,
                    "elapsed": round(elapsed, 2),
                    "prompt_len": len(prompt),
                    "result_len": len(result) if result else 0,
                })

            if result:
                return result

        if not fallback:
            break

    return None


def get_call_log() -> list:
    """获取LLM调用日志"""
    return _CALL_LOG.copy()


# ╔══════════════════════════════════════════════════╗
# ║  5. 抗AI检测处理                                   ║
# ╚══════════════════════════════════════════════════╝

# AI高频指纹词
AI_FINGERPRINTS = [
    "值得注意的是", "需要指出的是", "综上所述", "总而言之",
    "不言而喻", "显而易见", "毋庸置疑", "众所周知",
    "在这方面", "从这个角度来看", "在此基础上",
    "具体来说", "换句话说", "也就是说",
    "令人振奋", "令人瞩目", "引人注目",
    "前所未有", "开创性的", "革命性的",
]

# 专利惯用替换
PATENT_IDIOMS = {
    "值得注意的是": ["如上所述", "根据上述分析", "参照所述结构特征"],
    "需要指出的是": ["进一步地", "在一些实施方式中", "作为优选"],
    "综上所述": ["基于上述技术方案", "依据前述实施例"],
    "总而言之": ["基于上述技术方案"],
    "具体来说": ["具体地"],
    "首先": ["在一种实施方式中"],
    "其次": ["在另一种实施方式中"],
    "最后": ["在又一种实施方式中"],
    "例如": ["例如但不限于", "示例性地"],
}

TECHNICAL_FILLERS = [
    "在本发明的一个优选实施方式中",
    "根据本发明的技术方案",
    "作为本发明的一个方面",
    "本领域技术人员可以理解",
    "在实际应用中",
    "经发明人研究发现",
    "根据发明人的实验结果",
]


def remove_ai_fingerprints(text: str) -> str:
    """移除AI典型句式"""
    result = text
    for phrase, replacements in PATENT_IDIOMS.items():
        if phrase in result:
            rep = random.choice(replacements) if replacements and replacements[0] else ""
            result = result.replace(phrase, rep, 1)
    # 删除过度修饰副词
    result = re.sub(r'极大地|显著地|有效地|巧妙地|创新性地|系统性地', '', result)
    # 删除感叹式评价
    result = re.sub(r'令人振奋的是[，,]?|令人瞩目的是[，,]?|前所未有的|开创性的|革命性的', '', result)
    # 清理
    result = re.sub(r'  +', ' ', result)
    result = re.sub(r'\n{3,}', '\n\n', result)
    result = re.sub(r'，，', '，', result)
    result = re.sub(r'。。', '。', result)
    return result.strip()


def vary_sentence_length(text: str) -> str:
    """调整句长变化，避免AI均匀节奏"""
    sentences = re.split(r'(。|；)', text)
    if len(sentences) < 4:
        return text
    result_parts = []
    i = 0
    while i < len(sentences):
        part = sentences[i]
        if i + 2 < len(sentences) and len(part) < 20 and random.random() < 0.18:
            sep = sentences[i + 1] if i + 1 < len(sentences) else ""
            next_part = sentences[i + 2] if i + 2 < len(sentences) else ""
            if len(next_part) < 30:
                result_parts.append(part + sep + next_part)
                i += 3
                continue
        result_parts.append(part)
        i += 1
    return "".join(result_parts)


def add_patent_texture(text: str) -> str:
    """添加专利文体质感"""
    paragraphs = text.split("\n\n")
    result = []
    for i, para in enumerate(paragraphs):
        if i > 0 and len(para) > 50 and random.random() < 0.12:
            filler = random.choice(TECHNICAL_FILLERS)
            para = filler + "，" + para[0].lower() + para[1:] if para else para
        result.append(para)
    return "\n\n".join(result)


def humanize_patent_text(text: str) -> str:
    """综合抗AI检测: 移除指纹 → 句长变化 → 专利质感"""
    text = remove_ai_fingerprints(text)
    text = vary_sentence_length(text)
    text = add_patent_texture(text)
    return text


# ╔══════════════════════════════════════════════════╗
# ║  6. 专利专用LLM调用                                ║
# ╚══════════════════════════════════════════════════╝

_PATENT_SYSTEM_PROMPT = """你是一位资深中国专利代理人，专注有机光电材料领域(OLED)。
你的任务是润色专利文书，严格遵循以下要求:
1. 使用标准中国发明专利撰写用语和格式
2. 句式多样化，混合长短句，避免排比和并列过多
3. 严禁使用以下AI典型表达: "值得注意的是""综上所述""显而易见""需要指出的是"
4. 严禁使用感叹号、过度修饰词(极大地/显著地/有效地)
5. 多使用专利惯用语: "所述""其特征在于""选自...中的一种或多种""作为优选"
6. 技术描述准确但留有余地，避免绝对化表述
7. 被动语态和名词化表达优先
只输出润色后的正文，不加任何解释、标题、标记。"""


def llm_polish_section(section_name: str, raw_text: str, context: dict = None,
                       api_key: str = None) -> str:
    """
    用LLM润色专利文书章节，然后抗AI检测处理。
    无LLM可用时fallback到纯本地处理。
    """
    ctx_str = ""
    if context:
        ctx_str = f"\n上下文: 角色={context.get('role','?')}, 骨架={context.get('scaffolds','?')}, 机制={context.get('mechanism','?')}"

    prompt = f"润色以下专利文书【{section_name}】:{ctx_str}\n\n{raw_text}"

    llm_result = call_llm(prompt, _PATENT_SYSTEM_PROMPT)

    if llm_result:
        return humanize_patent_text(llm_result)
    else:
        return humanize_patent_text(raw_text)


def llm_generate_innovation_analysis(parsed: dict, role_pred: dict) -> Optional[list]:
    """用LLM生成创新点分析，返回结构化列表或None"""
    system = """你是有机光电材料专利分析专家。根据分子结构和计算数据分析专利创新点。
以JSON数组输出，每个元素: {type, core_claim, support:[], risks:[], confidence:0-1}
type取值: scaffold_novelty / substituent_combo / performance_coupling / application_novelty / ligand_design
只输出JSON数组，不要markdown标记或其他内容。"""

    comp = parsed.get("computed_summary", {})
    prompt = f"""分子信息:
骨架: {', '.join(s.get('name','') for s in parsed.get('scaffolds',[])) or '未识别'}
给电子基: {', '.join(d.get('name','') for d in parsed.get('donor_subs',[])) or '无'}
吸电子基: {', '.join(a.get('name','') for a in parsed.get('acceptor_subs',[])) or '无'}
体系: {parsed.get('system_type','?')}, 角色: {role_pred.get('primary_role','?')}, 机制: {role_pred.get('mechanism','?')}
HOMO={comp.get('HOMO','?')} LUMO={comp.get('LUMO','?')} S1={comp.get('S1','?')} T1={comp.get('T1','?')}
ΔEST={comp.get('delta_est','?')} f={comp.get('f','?')} λ_h={comp.get('Lambda_hole_eV','?')} λ_e={comp.get('Lambda_electron_eV','?')}
分析2-4个专利创新点。"""

    result = call_llm(prompt, system)
    if result:
        try:
            clean = re.sub(r'```json\s*|```\s*', '', result).strip()
            data = json.loads(clean)
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, TypeError):
            pass
    return None
