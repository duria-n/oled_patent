"""
exporter.py — 专利文书导出模块
===============================
支持导出格式:
  - TXT: 纯文本专利文书
  - CSV: 批量分析汇总表
  - JSON: 完整PatentCase数据 (调试/归档)

使用:
  from export.exporter import export_patent_txt, export_batch_csv, export_case_json
"""

import json
import csv
from pathlib import Path
from typing import List

# 避免循环导入
import sys
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def build_case_audit_summary(case_dict: dict) -> dict:
    """
    提取A0输入门控 + 批量去重审计摘要，供JSON/TXT导出复用。
    """
    inp = case_dict.get("input", {}) or {}
    meta = case_dict.get("meta", {}) or {}
    ig = meta.get("input_guard", {}) or {}
    dm = meta.get("dedup", {}) or {}

    unit_conversions = ig.get("unit_conversions", []) or []
    range_warnings = ig.get("range_warnings", []) or []
    removed_fragments = ig.get("removed_fragments", []) or []
    missing_key_fields = ig.get("missing_key_fields", []) or []
    duplicate_row_indices = dm.get("duplicate_row_indices", []) or []
    conflict_fields = dm.get("conflict_fields", []) or []

    return {
        "molecule_name": inp.get("name") or inp.get("molecule_id") or "",
        "smiles": inp.get("smiles", ""),
        "trace_id": meta.get("trace_id"),
        "task_id": meta.get("task_id"),
        "row_index": meta.get("row_index"),
        "input_guard": {
            "status": ig.get("status", ""),
            "route": ig.get("route", ""),
            "fragment_count": ig.get("fragment_count"),
            "removed_fragments": removed_fragments,
            "missing_key_fields": missing_key_fields,
            "unit_conversion_count": len(unit_conversions),
            "range_warning_count": len(range_warnings),
            "unit_conversions": unit_conversions,
            "range_warnings": range_warnings,
        },
        "dedup": {
            "duplicate_count": int(dm.get("duplicate_count", 0) or 0),
            "duplicate_row_indices": duplicate_row_indices,
            "conflict_fields": conflict_fields,
        },
    }


def _build_case_audit_lines(case_dict: dict) -> List[str]:
    """
    组装TXT中的审计附录行文本。
    """
    s = build_case_audit_summary(case_dict)
    ig = s["input_guard"]
    dd = s["dedup"]
    lines = []

    lines.append("  输入门控审计:")
    if ig.get("status") or ig.get("route"):
        lines.append(f"    - 状态: {ig.get('status') or '?'}")
        lines.append(f"    - 路由: {ig.get('route') or '?'}")
    else:
        lines.append("    - 状态: 无A0门控信息（可能为历史旧数据）")

    if ig.get("fragment_count") is not None:
        lines.append(f"    - 片段数: {ig.get('fragment_count')}")
    if ig.get("removed_fragments"):
        lines.append(f"    - 去除片段: {', '.join(map(str, ig['removed_fragments']))}")
    if ig.get("missing_key_fields"):
        lines.append(f"    - 关键字段缺失: {', '.join(map(str, ig['missing_key_fields']))}")
    lines.append(f"    - 单位转换: {ig.get('unit_conversion_count', 0)}项")
    lines.append(f"    - 范围告警: {ig.get('range_warning_count', 0)}项")

    lines.append("  追踪信息:")
    lines.append(f"    - trace_id: {s.get('trace_id') or '-'}")
    lines.append(f"    - task_id: {s.get('task_id') or '-'}")
    lines.append(f"    - row_index: {s.get('row_index') if s.get('row_index') is not None else '-'}")

    if dd.get("duplicate_count") or dd.get("duplicate_row_indices") or dd.get("conflict_fields"):
        lines.append("  批量去重审计:")
        lines.append(f"    - 重复条目: {dd.get('duplicate_count', 0)}")
        if dd.get("duplicate_row_indices"):
            lines.append(f"    - 重复行号: {', '.join(map(str, dd['duplicate_row_indices']))}")
        if dd.get("conflict_fields"):
            lines.append(f"    - 冲突字段: {', '.join(map(str, dd['conflict_fields']))}")

    return lines


def export_patent_txt(case_dict: dict, output_path: str = None) -> str:
    """
    导出完整专利文书TXT。
    case_dict: PatentCase.to_dict() 的输出
    返回文本内容，如果output_path不为空则同时写入文件。
    """
    draft = case_dict.get("draft", {})
    name = case_dict.get("input", {}).get("name", "未命名化合物")

    sections = [
        ("=" * 60, ""),
        (f"  {draft.get('title', '无标题')}", ""),
        ("=" * 60, ""),
        ("【摘  要】", draft.get("abstract", "")),
        ("【技术领域】", draft.get("techField", "")),
        ("【背景技术】", draft.get("bgArt", "")),
        ("【发明内容】", draft.get("invention", "")),
        ("【权利要求书】", "\n\n".join(draft.get("claims", []))),
        ("【具体实施方式】", draft.get("embodiment", "")),
    ]

    lines = []
    for header, content in sections:
        lines.append(header)
        if content:
            lines.append(content)
        lines.append("")

    # 附录: 分析摘要
    lines.append("=" * 60)
    lines.append("  附录: 自动分析摘要")
    lines.append("=" * 60)

    rp = case_dict.get("role_prediction", {})
    lines.append(f"  材料角色: {rp.get('primary_role', '?')} ({rp.get('primary_score', 0):.0%})")
    lines.append(f"  发光机制: {rp.get('mechanism', '?')}")
    lines.append(f"  发射颜色: {rp.get('color', '?')}")

    rv = case_dict.get("review", {}).get("summary", {})
    lines.append(f"  审查评分: {rv.get('score', '?')}分 ({rv.get('grade', '?')})")

    nc = case_dict.get("novelty_check", {}).get("patentability_score", {})
    if nc:
        lines.append(f"  新颖性: N={nc.get('novelty','?')} I={nc.get('inventiveness','?')} S={nc.get('supportability','?')} ({nc.get('risk_level','?')})")

    # 附录: P2 基团/通式总结
    parsed = case_dict.get("parsed", {}) or {}
    gs = parsed.get("group_summary", {}) or {}
    fs = parsed.get("formula_summary", {}) or {}
    if gs or fs:
        lines.append("")
        lines.append("  P2中间层摘要:")
        sf = gs.get("structural_features", {}) or {}
        if sf:
            lines.append(f"    - 结构特征: D-A={bool(sf.get('has_da_architecture'))}, 刚性={sf.get('rigidity_level','?')}, 共轭={sf.get('conjugation_level','?')}")
        for imp in (gs.get("property_impacts", []) or [])[:3]:
            if imp.get("statement"):
                lines.append(f"    - 基团作用: {imp['statement']}")
        if fs.get("general_formula_draft"):
            lines.append(f"    - 通式: {fs.get('general_formula_label','通式(I)')} {fs.get('general_formula_draft')}")
        defs = fs.get("claim_variable_definitions", []) or []
        if defs:
            lines.append(f"    - 变量: {'; '.join(defs[:3])}")

    # 附录: P3 实施例链路摘要
    ex = (case_dict.get("draft", {}) or {}).get("example_pack", {}) or {}
    if ex:
        lines.append("")
        lines.append("  P3实施例摘要:")
        rep = ex.get("representative", {}) or {}
        dev = ex.get("device_example", {}) or {}
        lines.append(f"    - 代表化合物: {rep.get('name', 'Representative-1')} ({rep.get('id', 'Ex-1')})")
        lines.append(f"    - 对比例数量: {len(ex.get('comparatives', []) or [])}")
        if dev.get("structure"):
            lines.append(f"    - 器件结构: {dev.get('structure')}")
        if dev.get("target_eqe"):
            lines.append(f"    - 目标EQE: {dev.get('target_eqe')}")

    # 附录: P4 句子级溯源摘要
    st = (draft or {}).get("sentence_trace", {}) or {}
    if st:
        inv_t = st.get("invention", []) or []
        clm_t = st.get("claims", []) or []
        emb_t = st.get("embodiment", []) or []
        trace_schema = st.get("schema_version", "")
        schema_ver = (case_dict.get("evidence_chain", {}) or {}).get("schema_version", "")
        lines.append("")
        lines.append("  P4句子溯源摘要:")
        lines.append(
            f"    - 句子映射: 发明{len(inv_t)}条 / 权利要求{len(clm_t)}条 / 实施例{len(emb_t)}条"
        )
        if trace_schema:
            lines.append(f"    - 句子溯源版本: {trace_schema}")
        if schema_ver:
            lines.append(f"    - 证据链版本: {schema_ver}")

        if clm_t:
            lines.append("    - 权利要求证据映射(前5条):")
            for ct in clm_t[:5]:
                cno = ct.get("claim_no", "?")
                eids = [str(x) for x in (ct.get("evidence_ids", []) or []) if x]
                stypes = [str(x) for x in (ct.get("source_types", []) or []) if x]
                extra = f" | 来源={','.join(stypes)}" if stypes else ""
                lines.append(f"      · 权利要求{cno}: {', '.join(eids) if eids else '无证据ID'}{extra}")
            no_id_count = sum(1 for ct in clm_t if not (ct.get("evidence_ids") or []))
            if no_id_count:
                lines.append(f"    - 未绑定证据ID的权利要求条数: {no_id_count}")

    lines.append("")
    lines.extend(_build_case_audit_lines(case_dict))

    text = "\n".join(lines)

    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")

    return text


def export_batch_csv(cases: List[dict], output_path: str) -> None:
    """
    导出批量分析汇总CSV。
    cases: [PatentCase.to_dict(), ...] 列表
    """
    rows = []
    for c in cases:
        inp = c.get("input", {})
        rp = c.get("role_prediction", {})
        comp = c.get("parsed", {}).get("computed_summary", {})
        rv = c.get("review", {}).get("summary", {})
        nc = c.get("novelty_check", {}).get("patentability_score", {})
        scaffolds = c.get("parsed", {}).get("scaffolds", [])

        rows.append({
            "名称": inp.get("name", ""),
            "SMILES": inp.get("smiles", "")[:60],
            "体系": c.get("parsed", {}).get("system_type", ""),
            "骨架": "/".join(s.get("abbr", "") for s in scaffolds),
            "角色": rp.get("primary_role", ""),
            "角色分数": rp.get("primary_score", ""),
            "机制": rp.get("mechanism", ""),
            "颜色": rp.get("color", ""),
            "波长nm": comp.get("emission_wavelength_nm", ""),
            "ΔEST": comp.get("delta_est", ""),
            "T1": comp.get("T1", ""),
            "f": comp.get("f", ""),
            "HOMO": comp.get("HOMO", ""),
            "LUMO": comp.get("LUMO", ""),
            "创新点数": len(c.get("innovations", [])),
            "新颖性N": nc.get("novelty", ""),
            "新颖性I": nc.get("inventiveness", ""),
            "新颖性S": nc.get("supportability", ""),
            "风险": nc.get("risk_level", ""),
            "审查分": rv.get("score", ""),
            "审查级": rv.get("grade", ""),
            "权利要求数": len(c.get("draft", {}).get("claims", [])),
        })

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def export_case_json(case_dict: dict, output_path: str) -> None:
    """导出完整PatentCase JSON (调试/归档用)"""
    Path(output_path).write_text(
        json.dumps(case_dict, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8"
    )


def export_batch_json(cases: List[dict], output_dir: str) -> List[str]:
    """批量导出每个case为单独JSON文件，返回文件路径列表"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in cases:
        name = c.get("input", {}).get("name", "") or c.get("input", {}).get("molecule_id", "unknown")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        p = str(out / f"{safe}.json")
        export_case_json(c, p)
        paths.append(p)
    return paths
