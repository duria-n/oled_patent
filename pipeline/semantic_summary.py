"""
semantic_summary.py — P2: 基团总结/通式总结可执行模块
=======================================================
把“静态章节描述”转成可执行中间层输出，供创新点挖掘、文书生成与审查复用。

输出:
  - group_summary   : 结构语义 + 性质作用解释 + 证据句
  - formula_summary : 通式变量定义 + 优选范围 + claim片段草案
"""

from typing import Dict, List, Optional


def _pick(items: List[dict], keys: List[str]) -> List[dict]:
    out = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        out.append({k: it.get(k) for k in keys})
    return out


def _abbrs(items: List[dict]) -> List[str]:
    out = []
    for it in items or []:
        ab = str((it or {}).get("abbr", "")).strip()
        if ab and ab not in out:
            out.append(ab)
    return out


def _names(items: List[dict]) -> List[str]:
    out = []
    for it in items or []:
        nm = str((it or {}).get("name", "")).strip()
        if nm and nm not in out:
            out.append(nm)
    return out


def _fmt_range(center, pad, lo=None, hi=None, nd=3):
    if center is None:
        return None
    try:
        c = float(center)
    except (TypeError, ValueError):
        return None
    a = c - pad
    b = c + pad
    if lo is not None:
        a = max(lo, a)
    if hi is not None:
        b = min(hi, b)
    if a > b:
        a, b = b, a
    return {"min": round(a, nd), "max": round(b, nd)}


def build_group_summary(parsed: dict, role_prediction: Optional[dict] = None) -> dict:
    parsed = parsed or {}
    role_prediction = role_prediction or {}

    scaffolds = parsed.get("scaffolds", []) or []
    donors = parsed.get("donor_subs", []) or []
    acceptors = parsed.get("acceptor_subs", []) or []
    modifiers = parsed.get("modifiers", []) or []
    metal = parsed.get("metal_center") or []
    perov = parsed.get("perovskite", {}) or {}
    comp = parsed.get("computed_summary", {}) or {}
    mol_desc = parsed.get("mol_descriptors", {}) or {}
    het = parsed.get("heteroatom_stats", {}) or {}

    n_scaff = len(scaffolds)
    aromatic_rings = int(mol_desc.get("num_aromatic_rings") or 0)
    has_da = bool(donors and acceptors)
    has_metal = bool(metal)
    hetero_total = int(het.get("aromatic_N") or 0) + int(het.get("amine_N") or 0) + \
        int(het.get("aromatic_S") or 0) + int(het.get("aromatic_O") or 0)

    rigidity_level = "high" if (n_scaff >= 3 or aromatic_rings >= 4 or has_metal) else \
        ("medium" if (n_scaff >= 2 or aromatic_rings >= 2) else "low")

    conjugation_level = "high" if aromatic_rings >= 4 else ("medium" if aromatic_rings >= 2 else "low")
    bridge_features = []
    for k in ("BiPh", "Fl", "SBF", "Trp"):
        if any((x or {}).get("abbr") == k for x in scaffolds):
            bridge_features.append(k)

    impacts = []
    if donors:
        d = "、".join(_abbrs(donors))
        impacts.append({
            "factor": f"给电子基({d})",
            "target": "HOMO/空穴传输",
            "effect": "抬升HOMO并改善空穴注入",
            "statement": f"引入{d}给电子基可抬升HOMO并增强空穴传输能力。",
        })
    if acceptors:
        a = "、".join(_abbrs(acceptors))
        impacts.append({
            "factor": f"吸电子基({a})",
            "target": "LUMO/电子传输",
            "effect": "降低LUMO并改善电子注入",
            "statement": f"引入{a}吸电子基有助于降低LUMO并改善电子注入能力。",
        })
    if has_da:
        impacts.append({
            "factor": "D-A结构",
            "target": "ΔEST/激子转化",
            "effect": "降低ΔEST并促进RISC",
            "statement": "给受体协同形成D-A电荷转移构型，通常有利于降低ΔEST并提升RISC效率。",
        })
    if modifiers:
        m = "、".join(_abbrs(modifiers))
        impacts.append({
            "factor": f"修饰基({m})",
            "target": "稳定性/能级微调",
            "effect": "提升热稳定并微调能级",
            "statement": f"通过{m}等修饰基可提升分子稳定性并实现能级精细调节。",
        })
    if rigidity_level == "high":
        impacts.append({
            "factor": "高刚性共轭骨架",
            "target": "非辐射衰减",
            "effect": "抑制内转换和振动损耗",
            "statement": "多环高刚性骨架可抑制分子内振动导致的非辐射衰减，有利于保持发光效率。",
        })
    if has_metal:
        metals = "、".join(_abbrs(metal))
        impacts.append({
            "factor": f"金属中心({metals})",
            "target": "发光机制",
            "effect": "自旋轨道耦合增强",
            "statement": f"金属中心{metals}可增强自旋轨道耦合，支持磷光或金属相关发光过程。",
        })
    if perov.get("is_perovskite"):
        impacts.append({
            "factor": "钙钛矿ABX3框架",
            "target": "激子与色纯度",
            "effect": "高色纯度与可调发光",
            "statement": "钙钛矿离子框架可提供可调发光波段与较高色纯度，适合特定波段发光器件。",
        })

    evidence_sentences = []
    for it in impacts[:6]:
        st = (it or {}).get("statement")
        if st:
            evidence_sentences.append(st)

    de = comp.get("delta_est")
    if de is not None:
        try:
            evidence_sentences.append(f"计算显示ΔEST={float(de):.4f} eV，可作为发光机制判断的重要证据。")
        except (TypeError, ValueError):
            pass
    t1 = comp.get("T1")
    if t1 is not None:
        try:
            evidence_sentences.append(f"T1={float(t1):.3f} eV，支撑主体限域能力与三线态管理分析。")
        except (TypeError, ValueError):
            pass
    lh = comp.get("Lambda_hole_eV")
    le = comp.get("Lambda_electron_eV")
    if lh is not None and le is not None:
        try:
            evidence_sentences.append(f"重组能 λh/λe={float(lh):.3f}/{float(le):.3f} eV，可用于评估载流子传输平衡。")
        except (TypeError, ValueError):
            pass

    return {
        "schema_version": "group_summary.v1",
        "core_scaffold": {
            "primary": (scaffolds[0] if scaffolds else None),
            "all": _pick(scaffolds, ["abbr", "name", "count", "strength", "desc"]),
        },
        "functional_groups": {
            "donors": _pick(donors, ["abbr", "name", "count", "strength", "desc"]),
            "acceptors": _pick(acceptors, ["abbr", "name", "count", "strength", "desc"]),
            "modifiers": _pick(modifiers, ["abbr", "name", "count", "strength", "desc"]),
        },
        "structural_features": {
            "system_type": parsed.get("system_type", "organic"),
            "has_da_architecture": has_da,
            "rigidity_level": rigidity_level,
            "conjugation_level": conjugation_level,
            "bridge_features": bridge_features,
            "heteroatom_rich": hetero_total >= 4,
            "metal_center": _pick(metal, ["abbr", "name", "desc"]) if has_metal else [],
            "perovskite": {
                "is_perovskite": bool(perov.get("is_perovskite")),
                "metals": perov.get("metals", []),
                "cations": perov.get("cations", []),
                "halides": perov.get("halides", []),
            },
        },
        "role_context": {
            "primary_role": role_prediction.get("primary_role", ""),
            "mechanism": role_prediction.get("mechanism", ""),
            "color": role_prediction.get("color", ""),
        },
        "property_impacts": impacts,
        "evidence_sentences": evidence_sentences,
    }


def build_formula_summary(parsed: dict, role_prediction: Optional[dict] = None) -> dict:
    parsed = parsed or {}
    role_prediction = role_prediction or {}

    scaffolds = parsed.get("scaffolds", []) or []
    donors = parsed.get("donor_subs", []) or []
    acceptors = parsed.get("acceptor_subs", []) or []
    modifiers = parsed.get("modifiers", []) or []
    metal = parsed.get("metal_center") or []
    perov = parsed.get("perovskite", {}) or {}
    comp = parsed.get("computed_summary", {}) or {}

    scaff_abbr = _abbrs(scaffolds)
    donor_abbr = _abbrs(donors)
    acceptor_abbr = _abbrs(acceptors)
    mod_abbr = _abbrs(modifiers)
    metal_abbr = _abbrs(metal)

    primary_role = role_prediction.get("primary_role", "")
    mechanism = role_prediction.get("mechanism", "")
    system = parsed.get("system_type", "organic")

    variable_sites = []
    substituent_sets = {}

    if scaff_abbr:
        variable_sites.append({
            "site": "Ar1",
            "role": "core_scaffold",
            "description": "核心骨架单元",
            "candidates": scaff_abbr,
        })
        substituent_sets["Ar1"] = scaff_abbr
    elif not perov.get("is_perovskite") and not metal_abbr:
        # 无明确骨架识别时保留通式核心位定义，避免claim变量悬空
        variable_sites.append({
            "site": "Ar1",
            "role": "core_scaffold",
            "description": "核心骨架单元",
            "candidates": ["芳香或杂芳核心"],
        })
        substituent_sets["Ar1"] = ["芳香或杂芳核心"]

    if donor_abbr:
        variable_sites.append({
            "site": "D1",
            "role": "donor_substituent",
            "description": "给电子取代基",
            "candidates": donor_abbr,
        })
        substituent_sets["D1"] = donor_abbr

    if acceptor_abbr:
        variable_sites.append({
            "site": "A1",
            "role": "acceptor_substituent",
            "description": "吸电子取代基",
            "candidates": acceptor_abbr,
        })
        substituent_sets["A1"] = acceptor_abbr

    if mod_abbr:
        variable_sites.append({
            "site": "X1",
            "role": "modifier",
            "description": "修饰基",
            "candidates": mod_abbr,
        })
        substituent_sets["X1"] = mod_abbr

    if metal_abbr:
        variable_sites.append({
            "site": "M1",
            "role": "metal_center",
            "description": "金属中心",
            "candidates": metal_abbr,
        })
        substituent_sets["M1"] = metal_abbr
        ligand_cands = scaff_abbr or ["含N杂芳配体", "C^N配体"]
        variable_sites.append({
            "site": "L1",
            "role": "ligand",
            "description": "主配体单元",
            "candidates": ligand_cands,
        })
        variable_sites.append({
            "site": "L2",
            "role": "ligand",
            "description": "辅助配体单元",
            "candidates": ["β-二酮配体", "吡啶甲酸配体", "其他辅助配体"],
        })
        substituent_sets["L1"] = ligand_cands
        substituent_sets["L2"] = ["β-二酮配体", "吡啶甲酸配体", "其他辅助配体"]

    if perov.get("is_perovskite"):
        for site, desc, key in (
            ("A_site", "有机/无机阳离子位", "cations"),
            ("B_site", "金属位", "metals"),
            ("X_site", "卤素位", "halides"),
        ):
            vals = perov.get(key, []) or []
            if vals:
                variable_sites.append({
                    "site": site,
                    "role": "perovskite_site",
                    "description": desc,
                    "candidates": vals,
                })
                substituent_sets[site] = vals

    # 角色化优选范围（claim范围与说明书支持的中间层）
    preferred_ranges = []
    range_spec = [
        ("HOMO", 0.30, -12.0, -1.0, 3),
        ("LUMO", 0.30, -8.0, 1.0, 3),
        ("delta_est", 0.05, 0.0, 1.0, 4),
        ("T1", 0.15, 0.0, 6.0, 3),
        ("f", 0.08, 0.0, 2.0, 4),
        ("Lambda_hole_eV", 0.05, 0.0, 5.0, 3),
        ("Lambda_electron_eV", 0.08, 0.0, 5.0, 3),
        ("emission_wavelength_nm", 20.0, 250.0, 900.0, 1),
    ]
    for field, pad, lo, hi, nd in range_spec:
        rr = _fmt_range(comp.get(field), pad, lo=lo, hi=hi, nd=nd)
        if rr:
            preferred_ranges.append({
                "field": field,
                "min": rr["min"],
                "max": rr["max"],
                "source": "computed_centered_window",
            })

    # 默认范围兜底（避免缺失数据时通式无约束）
    if not any(x["field"] == "HOMO" for x in preferred_ranges):
        preferred_ranges.append({"field": "HOMO", "min": -6.0, "max": -5.0, "source": "default"})
    if not any(x["field"] == "LUMO" for x in preferred_ranges):
        preferred_ranges.append({"field": "LUMO", "min": -3.5, "max": -2.0, "source": "default"})

    if primary_role in ("host", "bipolar_host") and not any(x["field"] == "T1" for x in preferred_ranges):
        preferred_ranges.append({"field": "T1", "min": 2.5, "max": 4.0, "source": "role_default"})
    if "tadf" in mechanism.lower() and not any(x["field"] == "delta_est" for x in preferred_ranges):
        preferred_ranges.append({"field": "delta_est", "min": 0.01, "max": 0.25, "source": "mechanism_default"})

    mother_nucleus = " / ".join(_names(scaffolds)) if scaffolds else "芳杂环母核"
    label = "通式(I)"

    if perov.get("is_perovskite"):
        formula_draft = "A_site_xB_site_yX_site_3"
    elif metal_abbr:
        formula_draft = "[M1(L1)(L2)]"
    else:
        left = "D1-" if donor_abbr else ""
        right_a = "-A1" if acceptor_abbr else ""
        right_x = "-X1" if mod_abbr else ""
        core = "Ar1"
        formula_draft = f"{left}{core}{right_a}{right_x}"

    claim_var_defs = []
    for vs in variable_sites:
        site = vs["site"]
        vals = "、".join(vs.get("candidates", [])[:8]) or "至少一种可接受取代基"
        claim_var_defs.append(f"{site}表示{vals}")

    range_lines = []
    for r in preferred_ranges:
        range_lines.append(f"{r['field']}为{r['min']}~{r['max']}")

    snippet_parts = [f"一种化合物，满足{label}: {formula_draft}。"]
    if claim_var_defs:
        snippet_parts.append("其中，" + "；".join(claim_var_defs[:4]) + "。")
    if range_lines:
        snippet_parts.append("优选地，" + "，".join(range_lines[:3]) + "。")

    return {
        "schema_version": "formula_summary.v1",
        "general_formula_label": label,
        "mother_nucleus": mother_nucleus,
        "general_formula_draft": formula_draft,
        "variable_sites": variable_sites,
        "substituent_sets": substituent_sets,
        "preferred_ranges": preferred_ranges,
        "claim_variable_definitions": claim_var_defs,
        "claim_snippet": "".join(snippet_parts),
        "context": {
            "primary_role": primary_role,
            "mechanism": mechanism,
            "system_type": system,
        },
    }
