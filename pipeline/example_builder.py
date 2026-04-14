"""
example_builder.py — P3: 实施例/对比例/器件例生成
===================================================
把实施例从静态占位文案升级为可执行生成链路。
"""

from typing import Dict, List


def _as_float(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt(v, nd=3):
    f = _as_float(v)
    if f is None:
        return "—"
    return f"{f:.{nd}f}"


def _copy_metric_row(base: dict, shifts: dict) -> dict:
    row = {}
    for k, v in (base or {}).items():
        fv = _as_float(v)
        if fv is None:
            row[k] = None
            continue
        row[k] = fv + float(shifts.get(k, 0.0))
    return row


def _build_synthesis_steps(parsed: dict, role_pred: dict) -> List[str]:
    system = parsed.get("system_type", "organic")
    donors = parsed.get("donor_subs", []) or []
    acceptors = parsed.get("acceptor_subs", []) or []
    modifiers = parsed.get("modifiers", []) or []
    metal = parsed.get("metal_center") or []
    perov = parsed.get("perovskite", {}) or {}
    formula_summary = parsed.get("formula_summary", {}) or {}

    if perov.get("is_perovskite"):
        return [
            "在氮气保护下配制A位盐、B位金属卤化物和卤素源前驱液，摩尔比按通式位点配比控制。",
            "采用旋涂或刮涂成膜并进行分步退火，形成致密发光层薄膜。",
            "通过XRD和稳态PL确认晶相与发光峰位，再用于器件集成。",
        ]

    if metal:
        m = "、".join((x or {}).get("abbr", "") for x in metal if (x or {}).get("abbr"))
        return [
            "先合成含N杂芳主配体L1与辅助配体L2中间体，并进行纯化表征。",
            f"将主配体、辅助配体与{m or '金属前驱体'}在惰性气氛下络合反应，得到目标配合物。",
            "经柱层析或重结晶纯化后，进行NMR/MS/元素分析确认结构与纯度。",
        ]

    steps = []
    if formula_summary.get("general_formula_draft"):
        steps.append(f"根据{formula_summary.get('general_formula_label', '通式(I)')}({formula_summary.get('general_formula_draft')})选择起始芳香卤化物与硼酸酯片段。")
    else:
        steps.append("选择目标骨架对应的芳香卤化物与偶联片段构建核心分子框架。")

    if donors or acceptors:
        steps.append("通过Suzuki偶联或Buchwald-Hartwig偶联组装给/受体片段，控制位点选择性。")
    else:
        steps.append("通过逐步偶联与关环反应构建多环共轭骨架。")

    if modifiers:
        steps.append("在后修饰步骤引入卤素或弱电子修饰基，实现能级与稳定性微调。")

    steps.append("最终产物经柱层析与重结晶纯化，采用NMR、HRMS与HPLC确认结构和纯度。")
    return steps


def _build_comparatives(parsed: dict, comp: dict) -> List[dict]:
    donors = parsed.get("donor_subs", []) or []
    acceptors = parsed.get("acceptor_subs", []) or []
    modifiers = parsed.get("modifiers", []) or []
    scaffolds = parsed.get("scaffolds", []) or []

    comps = []
    cid = 1

    def add_cmp(strategy: str, desc: str, expect: str, shifts: dict):
        nonlocal cid
        comps.append({
            "id": f"CE-{cid}",
            "strategy": strategy,
            "description": desc,
            "expected_effect": expect,
            "metric_row": _copy_metric_row(comp, shifts),
        })
        cid += 1

    if acceptors:
        aa = "、".join((x or {}).get("abbr", "") for x in acceptors if (x or {}).get("abbr"))
        add_cmp(
            "remove_acceptor",
            f"移除吸电子位点({aa})并保持骨架不变",
            "预期LUMO升高、ΔEST增大，电子注入能力下降",
            {"LUMO": 0.20, "delta_est": 0.06, "f": -0.03, "emission_wavelength_nm": -20.0},
        )

    if donors:
        dd = "、".join((x or {}).get("abbr", "") for x in donors if (x or {}).get("abbr"))
        add_cmp(
            "remove_donor",
            f"移除给电子位点({dd})并保持受体不变",
            "预期HOMO降低、辐射跃迁强度下降，空穴注入能力减弱",
            {"HOMO": -0.20, "delta_est": 0.04, "f": -0.02},
        )

    if modifiers:
        mm = "、".join((x or {}).get("abbr", "") for x in modifiers if (x or {}).get("abbr"))
        add_cmp(
            "remove_modifier",
            f"去除修饰基({mm})并保持主骨架",
            "预期稳定性和传输平衡下降，重组能升高",
            {"Lambda_hole_eV": 0.03, "Lambda_electron_eV": 0.03},
        )

    if not comps:
        sc = "、".join((x or {}).get("abbr", "") for x in scaffolds if (x or {}).get("abbr")) or "core"
        add_cmp(
            "simplify_scaffold",
            f"将{sc}骨架简化为单一芳环体系",
            "预期刚性下降、T1下降，器件效率与寿命降低",
            {"T1": -0.20, "f": -0.02},
        )

    return comps[:3]


def _role_target_eqe(role_pred: dict) -> str:
    role = role_pred.get("primary_role", "")
    mech = (role_pred.get("mechanism", "") or "").lower()
    if "tadf" in mech:
        return ">=15%"
    if "phosphor" in mech:
        return ">=18%"
    if role == "uv_emitter":
        return ">=3%"
    if role in ("host", "bipolar_host"):
        return ">=10%"
    return ">=5%"


def build_example_pack(case, device_template: dict) -> dict:
    """
    case: PatentCase
    device_template: data/device_templates.yaml 中选中的模板项
    """
    parsed = case.parsed or {}
    role_pred = case.role_prediction or {}
    comp = parsed.get("computed_summary", {}) or {}
    formula_summary = parsed.get("formula_summary", {}) or {}
    group_summary = parsed.get("group_summary", {}) or {}

    scaff = parsed.get("scaffolds", []) or []
    scaff_text = "、".join((x or {}).get("name", "") for x in scaff if (x or {}).get("name")) or "芳杂环"

    representative = {
        "id": "Ex-1",
        "name": case.input.get("name") or case.input.get("molecule_id") or "Representative-1",
        "smiles": case.get_smiles(),
        "formula_label": formula_summary.get("general_formula_label", "通式(I)"),
        "formula_draft": formula_summary.get("general_formula_draft", "Ar1"),
        "design_rationale": [
            f"以{scaff_text}为核心骨架进行电子结构设计。",
            *[(x or {}).get("statement", "") for x in (group_summary.get("property_impacts", []) or [])[:2] if (x or {}).get("statement")],
        ],
    }

    synthesis_steps = _build_synthesis_steps(parsed, role_pred)
    comparatives = _build_comparatives(parsed, comp)

    base_row = _copy_metric_row(comp, {})
    base_row["item"] = "Ex-1"
    base_row["note"] = "本发明代表化合物"

    effect_rows = [base_row]
    for ce in comparatives:
        row = dict(ce.get("metric_row", {}))
        row["item"] = ce["id"]
        row["note"] = ce["description"]
        effect_rows.append(row)

    dev = device_template or {}
    device_example = {
        "id": "DE-1",
        "structure": dev.get("structure", "ITO / HTL / EML / ETL / LiF / Al"),
        "role_in_device": dev.get("role_in_device", "发光层功能材料"),
        "concentration": dev.get("concentration", "1-30 wt%"),
        "comparisons": dev.get("comparisons", []),
        "key_metrics": dev.get("key_metrics", []),
        "target_eqe": _role_target_eqe(role_pred),
    }

    return {
        "schema_version": "example_pack.v1",
        "representative": representative,
        "synthesis_steps": synthesis_steps,
        "comparatives": comparatives,
        "device_example": device_example,
        "effect_table": effect_rows,
    }


def format_effect_table(rows: List[dict]) -> str:
    """
    生成实施例中的纯文本对比表。
    """
    rows = rows or []
    headers = ["Item", "HOMO", "LUMO", "ΔEST", "T1", "f", "λ_h", "λ_e", "λ(nm)", "说明"]
    lines = [" | ".join(headers)]
    lines.append("-" * 108)

    for r in rows:
        line = [
            str(r.get("item", "")),
            _fmt(r.get("HOMO"), 3),
            _fmt(r.get("LUMO"), 3),
            _fmt(r.get("delta_est"), 4),
            _fmt(r.get("T1"), 3),
            _fmt(r.get("f"), 4),
            _fmt(r.get("Lambda_hole_eV"), 3),
            _fmt(r.get("Lambda_electron_eV"), 3),
            _fmt(r.get("emission_wavelength_nm"), 1),
            str(r.get("note", "")),
        ]
        lines.append(" | ".join(line))

    return "\n".join(lines)
