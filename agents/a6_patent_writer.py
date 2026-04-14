"""
a6_patent_writer.py — Agent 6: 专利文书生成
=============================================
对标 AI-Scientist-v2 的 writeup phase。
根据前5个Agent的输出，动态选择模板并生成专利文书草案。

关键设计:
  - 根据 primary_role 选择背景技术/权利要求模板
  - 证据链中 confidence=low 的内容标注"需实验验证"
  - 权利要求根据创新点类型动态组合
  - 器件实施例根据材料角色自动规划
"""

from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase
from pipeline.semantic_summary import build_group_summary, build_formula_summary
from pipeline.example_builder import build_example_pack, format_effect_table

import yaml
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_TMPL_DIR = Path(__file__).resolve().parent.parent / "templates"

# ── 从YAML加载模板 (懒加载) ──
_DEVICE_CACHE = None
_PATENT_TMPL_CACHE = None

def _load_device_templates():
    global _DEVICE_CACHE
    if _DEVICE_CACHE is not None:
        return _DEVICE_CACHE
    p = _DATA_DIR / "device_templates.yaml"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            _DEVICE_CACHE = yaml.safe_load(f) or {}
    else:
        _DEVICE_CACHE = {}
    return _DEVICE_CACHE

def _load_patent_templates():
    global _PATENT_TMPL_CACHE
    if _PATENT_TMPL_CACHE is not None:
        return _PATENT_TMPL_CACHE
    p = _TMPL_DIR / "patent_templates.yaml"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            _PATENT_TMPL_CACHE = yaml.safe_load(f) or {}
    else:
        _PATENT_TMPL_CACHE = {}
    return _PATENT_TMPL_CACHE

def _get_background(key):
    tmpl = _load_patent_templates()
    bgs = tmpl.get("background", {})
    text = bgs.get(key) or bgs.get("generic", "")
    return text.strip()

def _get_device(key):
    devs = _load_device_templates()
    return devs.get(key) or devs.get("host", {})


class PatentWriter(BaseAgent):
    name = "Agent6_PatentWriter"
    TRACE_SCHEMA_VERSION = "sentence_trace.v1"
    _SOURCE_TYPES = {"rdkit", "dft", "rule", "prior_art", "llm_inference"}
    _CONFIDENCE_LEVELS = {"high", "medium", "low", "info"}

    @staticmethod
    def _all_evidence(evidence_chain: dict) -> list:
        out = []
        for k in ("structure", "property", "technical_effect"):
            out.extend((evidence_chain or {}).get(k, []) or [])
        return out

    def _build_evidence_index(self, evidence_chain: dict) -> dict:
        by_id = {}
        by_tag = {}
        for e in self._all_evidence(evidence_chain):
            eid = e.get("evidence_id")
            if eid:
                by_id[eid] = e

            text = " ".join([
                str(e.get("claim", "")),
                " ".join(str(x) for x in (e.get("support_span", []) or [])),
            ])

            tags = []
            if "HOMO" in text:
                tags.append("HOMO")
            if "LUMO" in text:
                tags.append("LUMO")
            if "ΔEST" in text or "delta_est" in text or "单-三线态" in text:
                tags.append("delta_est")
            if "T1" in text or "三线态" in text:
                tags.append("T1")
            if "振子强度" in text:
                tags.append("f")
            if "λ_h" in text or "Lambda_hole" in text or "空穴重组能" in text:
                tags.append("lambda_h")
            if "λ_e" in text or "Lambda_electron" in text or "电子重组能" in text:
                tags.append("lambda_e")
            if "波长" in text or "nm" in text:
                tags.append("wavelength")
            if "TADF" in text or "延迟荧光" in text:
                tags.append("tadf_effect")
            if "金属" in text or "配位" in text:
                tags.append("metal_effect")

            for t in tags:
                by_tag.setdefault(t, []).append(e)

        return {"by_id": by_id, "by_tag": by_tag}

    @staticmethod
    def _pick_evidence(evidence_idx: dict, tag: str, section: str = None, min_conf: str = None):
        rank = {"high": 3, "medium": 2, "low": 1}
        need = rank.get(min_conf, 0) if min_conf else 0
        cand = sorted(
            evidence_idx.get("by_tag", {}).get(tag, []),
            key=lambda x: rank.get(str(x.get("confidence", "medium")), 2),
            reverse=True,
        )
        for e in cand:
            if section and section not in (e.get("allowed_sections") or []):
                continue
            if rank.get(str(e.get("confidence", "medium")), 2) < need:
                continue
            return e
        return None

    @classmethod
    def _normalize_source_types(cls, source_types) -> list:
        out = []
        seen = set()
        for st in source_types or []:
            x = str(st or "").strip().lower()
            if not x:
                continue
            if x not in cls._SOURCE_TYPES:
                x = "rule"
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        return out

    @classmethod
    def _normalize_confidence(cls, confidence: str) -> str:
        c = str(confidence or "info").strip().lower()
        return c if c in cls._CONFIDENCE_LEVELS else "info"

    def _normalize_trace_entries(self, entries: list, section: str) -> list:
        out = []
        pref = {"invention": "INV", "claims": "CLM", "embodiment": "EMB"}.get(section, "GEN")

        for idx, raw in enumerate(entries or [], start=1):
            rec = dict(raw or {})

            # evidence_ids 去重且保持顺序
            eids = []
            seen = set()
            for x in (rec.get("evidence_ids") or []):
                if not x or x in seen:
                    continue
                seen.add(x)
                eids.append(x)

            source_types = []
            raw_source_types = rec.get("source_types")
            if isinstance(raw_source_types, (list, tuple, set)):
                source_types.extend(raw_source_types)
            elif raw_source_types:
                source_types.append(raw_source_types)
            if rec.get("source_type"):
                source_types.append(rec.get("source_type"))
            source_types = self._normalize_source_types(source_types)

            sentence_no = rec.get("sentence_no")
            claim_no = rec.get("claim_no")
            if section == "claims":
                try:
                    claim_no = int(claim_no) if claim_no is not None else int(sentence_no or idx)
                except (TypeError, ValueError):
                    claim_no = idx
                sentence_no = claim_no
            else:
                try:
                    sentence_no = int(sentence_no) if sentence_no is not None else idx
                except (TypeError, ValueError):
                    sentence_no = idx
                claim_no = None

            trace_id = rec.get("trace_id") or f"ST-{pref}-{idx:03d}"
            item = {
                "trace_id": str(trace_id),
                "section": section,
                "sentence_no": sentence_no,
                "claim_no": claim_no,
                "text": str(rec.get("text", "")).strip(),
                "evidence_ids": eids,
                "source_types": source_types,
                "confidence": self._normalize_confidence(rec.get("confidence", "info")),
            }
            if source_types:
                item["source_type"] = source_types[0]
            out.append(item)

        return out

    def _build_sentence_trace(self, invention_trace: list, claim_trace: list, embodiment_trace: list) -> dict:
        return {
            "schema_version": self.TRACE_SCHEMA_VERSION,
            "invention": self._normalize_trace_entries(invention_trace, "invention"),
            "claims": self._normalize_trace_entries(claim_trace, "claims"),
            "embodiment": self._normalize_trace_entries(embodiment_trace, "embodiment"),
        }

    def process(self, case: PatentCase) -> PatentCase:
        parsed = case.parsed
        role_pred = case.role_prediction
        # P2: 以角色信息刷新通式/基团总结，供文书直接消费
        parsed["group_summary"] = build_group_summary(parsed, role_pred)
        parsed["formula_summary"] = build_formula_summary(parsed, role_pred)
        case.parsed = parsed

        innovations = case.innovations
        evidence = case.evidence_chain
        comp = parsed.get("computed_summary", {})

        primary_role = role_pred.get("primary_role", "generic_oled_material")
        mechanism = role_pred.get("mechanism", "unknown")
        color = role_pred.get("color", "未知")
        system = parsed.get("system_type", "organic")
        smiles = case.get_smiles()

        scaff_names = "、".join(s["name"] for s in parsed.get("scaffolds", [])) or "芳杂环"
        donor_names = "、".join(d["name"] for d in parsed.get("donor_subs", []))
        acceptor_names = "、".join(a["name"] for a in parsed.get("acceptor_subs", []))
        all_groups = scaff_names
        if donor_names: all_groups += "、" + donor_names
        if acceptor_names: all_groups += "、" + acceptor_names

        # ── 选择模板 ──
        bg_key = self._select_bg_template(primary_role, mechanism, system)
        device_key = self._select_device_template(primary_role, mechanism)
        device_cfg = _get_device(device_key)
        example_pack = build_example_pack(case, device_cfg)
        evidence_idx = self._build_evidence_index(evidence)

        # ── 生成各章节 ──
        title = self._gen_title(scaff_names, primary_role, mechanism, system)
        tech_field = self._gen_tech_field(scaff_names, primary_role)
        background = _get_background(bg_key)
        invention, invention_trace = self._gen_invention(case)
        claims, claim_trace = self._gen_claims(case, evidence_idx)
        embodiment, embodiment_trace = self._gen_embodiment(case, device_cfg, example_pack)
        abstract = self._gen_abstract(case)

        # ── LLM润色 + 抗AI检测处理 ──
        try:
            from pipeline.llm_helper import llm_polish_section, humanize_patent_text
            ctx = {"role": primary_role, "scaffolds": scaff_names, "mechanism": mechanism}

            # 对关键章节进行LLM润色 (背景技术/发明内容/摘要)
            background = llm_polish_section("背景技术", background, ctx)
            invention = llm_polish_section("发明内容", invention, ctx)
            abstract = llm_polish_section("摘要", abstract, ctx)
            embodiment = llm_polish_section("实施例", embodiment, ctx)

            # 权利要求只做抗AI处理，不做LLM改写(避免改变法律含义)
            claims = [humanize_patent_text(c) for c in claims]
            # 更新claim trace文本为最终版本
            for i, ct in enumerate(claim_trace):
                if i < len(claims):
                    ct["text"] = claims[i]

            case.log(self.name, "已完成LLM润色+抗AI检测处理")
        except Exception as e:
            case.log(self.name, f"LLM润色跳过: {e}")

        sentence_trace = self._build_sentence_trace(invention_trace, claim_trace, embodiment_trace)
        trace_total = (
            len(sentence_trace.get("invention", []))
            + len(sentence_trace.get("claims", []))
            + len(sentence_trace.get("embodiment", []))
        )

        case.draft = {
            "title": title,
            "abstract": abstract,
            "techField": tech_field,
            "bgArt": background,
            "invention": invention,
            "claims": claims,
            "embodiment": embodiment,
            "example_pack": example_pack,
            "sentence_trace": sentence_trace,
            "template_used": {"background": bg_key, "device": device_key},
        }

        case.log(
            self.name,
            f"文书生成完成: 模板={bg_key}/{device_key}, 权利要求{len(claims)}条, "
            f"P4句子溯源={trace_total}条",
        )
        return case

    def _select_bg_template(self, role, mechanism, system):
        if "tadf" in mechanism: return "tadf"
        if "phosphor" in mechanism or system in ("ir_complex","pt_complex"): return "phosphor"
        if role == "host" or role == "bipolar_host": return "host"
        if role in ("htm", "etm"): return "transport"
        if role == "uv_emitter": return "uv"
        return "generic"

    def _select_device_template(self, role, mechanism):
        if "tadf" in mechanism and role != "host": return "emitter_tadf"
        if "phosphor" in mechanism: return "emitter_phosphor"
        if role == "bipolar_host": return "bipolar_host"
        if role == "host": return "host"
        if role == "htm": return "htm"
        if role == "etm": return "etm"
        if role == "uv_emitter": return "uv_emitter"
        return "host"  # fallback

    def _gen_title(self, scaff, role, mechanism, system):
        role_desc = {
            "emitter_tadf": "热活化延迟荧光(TADF)", "emitter_phosphor": "磷光",
            "emitter_fluor": "荧光", "emitter_mr": "多重共振TADF",
            "host": "发光层主体", "bipolar_host": "双极传输主体",
            "htm": "空穴传输", "etm": "电子传输",
            "uv_emitter": "紫外/近紫外发光", "perovskite_emitter": "钙钛矿发光",
        }.get(role, "有机电致发光")
        return f"一种基于{scaff}骨架的{role_desc}化合物及其在有机光电器件中的应用"

    def _gen_tech_field(self, scaff, role):
        app = "有机电致发光器件"
        if role == "uv_emitter": app += "、紫外光电器件"
        if role == "perovskite_emitter": app += "、钙钛矿发光器件"
        return f"本发明属于有机光电材料技术领域，具体涉及一类以{scaff}为核心骨架的有机化合物、其制备方法及在{app}中的应用。"

    def _gen_invention(self, case):
        parsed = case.parsed
        comp = parsed.get("computed_summary", {})
        role_pred = case.role_prediction
        evidence = case.evidence_chain
        group_summary = parsed.get("group_summary", {}) or {}

        scaff = "、".join(s["name"] for s in parsed.get("scaffolds", [])) or "芳杂环"
        dn = "、".join(d["name"] for d in parsed.get("donor_subs", []))
        an = "、".join(a["name"] for a in parsed.get("acceptor_subs", []))

        points = []
        traces = []

        s0 = f"(1) 以{scaff}为核心骨架" + (f"，引入{dn}给电子修饰" if dn else "") + (f"，引入{an}吸电子修饰" if an else "")
        points.append(s0)
        traces.append({
            "section": "invention",
            "sentence_no": len(points),
            "text": s0,
            "evidence_ids": [],
            "source_types": ["rule"],
            "confidence": "info",
        })

        # P2: 基团作用解释前置到发明内容
        for imp in group_summary.get("property_impacts", [])[:2]:
            st = (imp or {}).get("statement")
            if st:
                points.append(f"({len(points)+1}) {st}")
                traces.append({
                    "section": "invention",
                    "sentence_no": len(points),
                    "text": points[-1],
                    "evidence_ids": [],
                    "source_types": ["rule"],
                    "confidence": "medium",
                })

        # 从证据链提取技术效果
        for i, eff in enumerate(evidence.get("technical_effect", [])[:5]):
            conf_mark = "" if eff["confidence"] == "high" else " [需实验验证]" if eff["confidence"] == "low" else ""
            sentence = f"({len(points)+1}) {eff['claim']}{conf_mark}"
            points.append(sentence)
            eid = eff.get("evidence_id")
            traces.append({
                "section": "invention",
                "sentence_no": len(points),
                "text": sentence,
                "evidence_ids": [eid] if eid else [],
                "source_types": [eff.get("source_type", "rule")],
                "confidence": eff.get("confidence", "medium"),
            })

        text = f"针对现有技术不足，本发明提供一类以{scaff}为核心骨架的有机化合物，实现以下技术效果：\n\n" + "\n\n".join(points)
        return text, traces

    def _gen_claims(self, case, evidence_idx: dict):
        parsed = case.parsed
        comp = parsed.get("computed_summary", {})
        role_pred = case.role_prediction
        innovations = case.innovations
        formula_info = case.parsed.get("scaffolds", [])
        formula_summary = parsed.get("formula_summary", {}) or {}

        scaff = "、".join(s["name"] for s in formula_info) or "芳杂环"
        dn = "、".join(d["name"] for d in parsed.get("donor_subs", [])) or None
        an = "、".join(a["name"] for a in parsed.get("acceptor_subs", [])) or None

        primary_role = role_pred.get("primary_role", "")
        mechanism = role_pred.get("mechanism", "")
        de = comp.get("delta_est")
        T1 = comp.get("T1")
        f_val = comp.get("f")
        HOMO = comp.get("HOMO"); LUMO = comp.get("LUMO")
        lh = comp.get("Lambda_hole_eV"); le = comp.get("Lambda_electron_eV")
        wl = comp.get("emission_wavelength_nm")

        pref_ranges = formula_summary.get("preferred_ranges", []) or []

        def _range_from_formula(field, default_text, nd=1):
            for r in pref_ranges:
                if (r or {}).get("field") != field:
                    continue
                try:
                    mn = float(r.get("min"))
                    mx = float(r.get("max"))
                    return f"{mn:.{nd}f}~{mx:.{nd}f}"
                except (TypeError, ValueError):
                    continue
            return default_text

        hl = _range_from_formula("HOMO", f"{HOMO-0.3:.1f}~{HOMO+0.3:.1f}" if HOMO else "-6.0~-5.0", nd=1)
        ll = _range_from_formula("LUMO", f"{LUMO-0.3:.1f}~{LUMO+0.3:.1f}" if LUMO else "-3.5~-2.0", nd=1)
        wlr = _range_from_formula("emission_wavelength_nm", f"{max(280,wl-20):.0f}~{min(780,wl+20):.0f}" if wl else "300~700", nd=0)
        formula_label = formula_summary.get("general_formula_label", "通式(I)")
        formula_draft = formula_summary.get("general_formula_draft", "")
        var_defs = formula_summary.get("claim_variable_definitions", []) or []
        scope_lines = []
        for r in pref_ranges:
            fd = (r or {}).get("field")
            mn = (r or {}).get("min")
            mx = (r or {}).get("max")
            if fd in ("HOMO", "LUMO", "delta_est", "T1", "f", "Lambda_hole_eV", "Lambda_electron_eV"):
                scope_lines.append(f"{fd}为{mn}~{mx}")
            if len(scope_lines) >= 3:
                break

        claims = []
        claim_trace = []

        def add_claim(text: str, evidence_ids=None):
            rank = {"high": 3, "medium": 2, "low": 1}
            inv_rank = {v: k for k, v in rank.items()}
            eids = []
            seen = set()
            for x in (evidence_ids or []):
                if not x or x in seen:
                    continue
                seen.add(x)
                eids.append(x)
            source_types = []
            conf_min = 99
            for eid in eids:
                rec = evidence_idx.get("by_id", {}).get(eid, {})
                st = rec.get("source_type")
                if st:
                    source_types.append(st)
                conf = str(rec.get("confidence", "medium")).lower()
                conf_min = min(conf_min, rank.get(conf, 2))
            claims.append(text)
            claim_trace.append({
                "section": "claims",
                "sentence_no": len(claims),
                "claim_no": len(claims),
                "text": text,
                "evidence_ids": eids,
                "source_types": sorted(set(source_types)),
                "confidence": inv_rank.get(conf_min, "info") if eids else "info",
            })

        # 独权1: 化合物
        c1_parts = [f"核心骨架选自{scaff}中的一种或多种"]
        if dn: c1_parts.append(f"给电子取代基选自{dn}中的一种或多种")
        if an: c1_parts.append(f"吸电子取代基选自{an}中的一种或多种")
        c1_prefix = f"1. 一种有机化合物，结构满足{formula_label}" + (f"：{formula_draft}" if formula_draft else "")
        c1_var = f"\n    其中，{'；'.join(var_defs[:4])}；" if var_defs else ""
        ev_homo = self._pick_evidence(evidence_idx, "HOMO", section="claims")
        ev_lumo = self._pick_evidence(evidence_idx, "LUMO", section="claims")
        add_claim(
            f"{c1_prefix}，其特征在于：\n    {'；'.join(c1_parts)}；{c1_var}\n    HOMO能级为{hl} eV，LUMO能级为{ll} eV。"
            ,
            evidence_ids=[(ev_homo or {}).get("evidence_id"), (ev_lumo or {}).get("evidence_id")],
        )

        # 从权2: 结构限定
        sub_parts = []
        if dn: sub_parts.append(dn)
        if an: sub_parts.append(an)
        sub_str = f"，取代基选自{'、'.join(sub_parts)}" if sub_parts else ""
        c2 = f"2. 根据权利要求1所述的化合物，其特征在于：核心骨架为{scaff}{sub_str}。"
        if scope_lines:
            c2 = c2[:-1] + f"，优选地，{'，'.join(scope_lines)}。"
        add_claim(c2)

        # 从权3: 性能限定
        perf_parts = []
        c3_eids = []
        ev_wl = self._pick_evidence(evidence_idx, "wavelength", section="claims")
        ev_f = self._pick_evidence(evidence_idx, "f", section="claims")
        ev_t1 = self._pick_evidence(evidence_idx, "T1", section="claims")
        if wl and ev_wl:
            perf_parts.append(f"发射波长位于{wlr} nm")
            c3_eids.append(ev_wl.get("evidence_id"))
        if f_val and ev_f:
            perf_parts.append(f"振子强度f ≥ {max(0.005, f_val*0.6):.3f}")
            c3_eids.append(ev_f.get("evidence_id"))
        if T1 and ev_t1:
            perf_parts.append(f"T1 ≥ {T1-0.15:.1f} eV")
            c3_eids.append(ev_t1.get("evidence_id"))
        add_claim(
            f"3. 根据权利要求1或2所述的化合物，其特征在于：{'，'.join(perf_parts) if perf_parts else '具有发光特性'}。",
            evidence_ids=c3_eids,
        )

        # 从权4: 机制特征
        ev_de = self._pick_evidence(evidence_idx, "delta_est", section="claims")
        ev_tadf_eff = self._pick_evidence(evidence_idx, "tadf_effect", section="claims")
        ev_metal = self._pick_evidence(evidence_idx, "metal_effect", section="claims")
        if "tadf" in mechanism and de is not None and ev_de:
            add_claim(
                f"4. 根据权利要求1-3任一项所述的化合物，其特征在于：ΔEST ≤ {de+0.05:.2f} eV，在室温下表现出热活化延迟荧光特性。",
                evidence_ids=[ev_de.get("evidence_id"), (ev_tadf_eff or {}).get("evidence_id")],
            )
        elif primary_role == "host" and T1 and ev_t1:
            add_claim(
                f"4. 根据权利要求1-3任一项所述的化合物，其特征在于：T1 ≥ {T1-0.15:.1f} eV，可作为OLED发光层主体材料，对掺杂剂三线态激子具有良好限域能力。",
                evidence_ids=[ev_t1.get("evidence_id")],
            )
        elif "phosphor" in mechanism and ev_metal:
            add_claim(
                f"4. 根据权利要求1-3任一项所述的化合物，其特征在于：含有金属配位中心，利用自旋轨道耦合实现磷光发射。",
                evidence_ids=[ev_metal.get("evidence_id")],
            )
        else:
            fallback = f"振子强度f ≥ {max(0.005,f_val*0.6):.3f}" if (f_val and ev_f) else "具有发光特性"
            add_claim(f"4. 根据权利要求1-3任一项所述的化合物，其特征在于：{fallback}。",
                      evidence_ids=[(ev_f or {}).get("evidence_id")])

        # 从权5: 传输性能
        ev_lh = self._pick_evidence(evidence_idx, "lambda_h", section="claims")
        ev_le = self._pick_evidence(evidence_idx, "lambda_e", section="claims")
        if lh and le:
            add_claim(
                f"5. 根据权利要求1-4任一项所述的化合物，其特征在于：空穴重组能 ≤ {lh+0.05:.2f} eV，电子重组能 ≤ {le+0.08:.2f} eV。",
                evidence_ids=[(ev_lh or {}).get("evidence_id"), (ev_le or {}).get("evidence_id")],
            )
        else:
            add_claim(f"5. 根据权利要求1-4任一项所述的化合物，其特征在于：具有载流子传输性能。")

        # 独权6: 器件
        add_claim(f"6. 一种有机电致发光器件，包括基板、阳极、功能层和阴极，其特征在于：所述功能层包含权利要求1-5任一项所述的有机化合物。")

        # 从权7: 器件用途
        role_desc = "TADF发光掺杂剂" if "tadf" in mechanism else "磷光掺杂剂" if "phosphor" in mechanism else "发光层主体材料或发光掺杂剂"
        add_claim(f"7. 根据权利要求6所述的器件，其特征在于：权利要求1-5所述化合物作为{role_desc}。")

        # 从权8: EQE
        eqe = "15" if "tadf" in mechanism else "18" if "phosphor" in mechanism else "3" if primary_role == "uv_emitter" else "5"
        add_claim(f"8. 根据权利要求6或7所述的器件，其特征在于：最大外量子效率(EQE) ≥ {eqe}%。")

        # 独权9: 应用
        app_list = "有机电致发光器件、有机照明装置"
        if primary_role == "uv_emitter": app_list += "、紫外光电器件、光引发体系、荧光探针"
        add_claim(f"9. 权利要求1-5任一项所述化合物在{app_list}中的应用。")

        # 从权10
        add_claim(f"10. 权利要求1-5任一项所述化合物作为{'主体材料' if primary_role in ('host','bipolar_host') else '发光材料'}的应用。")

        return claims, claim_trace

    def _gen_embodiment(self, case, device, example_pack):
        parsed = case.parsed
        comp = parsed.get("computed_summary", {})
        smiles = case.get_smiles()
        evidence = case.evidence_chain
        role_pred = case.role_prediction or {}
        rep = (example_pack or {}).get("representative", {}) or {}
        comparatives = (example_pack or {}).get("comparatives", []) or []
        synthesis_steps = (example_pack or {}).get("synthesis_steps", []) or []
        effect_rows = (example_pack or {}).get("effect_table", []) or []
        dev = (example_pack or {}).get("device_example", {}) or {}
        formula_summary = parsed.get("formula_summary", {}) or {}

        de = comp.get("delta_est")
        T1 = comp.get("T1")
        S1 = comp.get("S1")
        HOMO = comp.get("HOMO"); LUMO = comp.get("LUMO")
        f_val = comp.get("f")
        lh = comp.get("Lambda_hole_eV")
        le = comp.get("Lambda_electron_eV")
        wl = comp.get("emission_wavelength_nm")
        color = case.role_prediction.get("color", "?")

        lines = ["【具体实施方式】\n"]
        traces = []

        lines.append("实施例1：代表化合物与设计依据\n")
        lines.append(f"代表化合物编号：{rep.get('id', 'Ex-1')}，名称：{rep.get('name', 'Representative-1')}")
        lines.append(f"代表化合物SMILES：{rep.get('smiles', smiles)}")
        lines.append(f"结构通式：{rep.get('formula_label', '通式(I)')} {rep.get('formula_draft', formula_summary.get('general_formula_draft', 'Ar1'))}")
        if rep.get("design_rationale"):
            lines.append("设计依据：")
            for i, t in enumerate(rep.get("design_rationale", []), start=1):
                if t:
                    lines.append(f"  ({i}) {t}")
        lines.append("")

        lines.append("实施例2：量子化学与光物理指标\n")
        lines.append("采用Gaussian 16程序，在DFT B3LYP/6-31G(d)水平下进行基态几何结构优化，")
        lines.append("在优化构型基础上采用TD-DFT计算激发态性质。")
        lines.append(f"  HOMO: {f'{HOMO:.4f} eV' if HOMO else '—'}    LUMO: {f'{LUMO:.4f} eV' if LUMO else '—'}")
        lines.append(f"  S1:   {f'{S1:.4f} eV' if S1 else '—'}    T1:   {f'{T1:.4f} eV' if T1 else '—'}")
        lines.append(f"  ΔEST: {f'{de:.4f} eV' if de else '—'}    f:    {f'{f_val:.5f}' if f_val else '—'}")
        lines.append(f"  λ_h:  {f'{lh:.4f} eV' if lh else '—'}    λ_e:  {f'{le:.4f} eV' if le else '—'}")
        if wl:
            lines.append(f"  预计发射: ≈{wl:.0f} nm ({color})")
        lines.append("技术效果解释：")
        for eff in evidence.get("technical_effect", [])[:4]:
            conf_tag = "" if eff["confidence"] == "high" else " (推断，需实验验证)" if eff["confidence"] == "low" else " (合理推断)"
            sentence = f"  - {eff['claim']}{conf_tag}"
            lines.append(sentence)
            eid = eff.get("evidence_id")
            traces.append({
                "section": "embodiment",
                "sentence_no": len(traces) + 1,
                "text": sentence.strip(),
                "evidence_ids": [eid] if eid else [],
                "confidence": eff.get("confidence", "medium"),
                "source_types": [eff.get("source_type", "rule")],
            })
        lines.append("")

        lines.append("实施例3：合成路线建议\n")
        for i, st in enumerate(synthesis_steps, start=1):
            lines.append(f"步骤{i}: {st}")
        lines.append("")

        lines.append("实施例4：对比例设计\n")
        for ce in comparatives:
            lines.append(f"{ce.get('id', 'CE')}: {ce.get('description', '')}")
            lines.append(f"  预期变化: {ce.get('expected_effect', '')}")
        lines.append("")

        lines.append("实施例5：OLED器件制备与测试方案\n")
        lines.append(f"  器件结构：{dev.get('structure', device.get('structure', 'ITO / HTL / EML / ETL / LiF / Al'))}")
        lines.append(f"  材料角色：{dev.get('role_in_device', device.get('role_in_device', role_pred.get('primary_role', '功能层材料')))}")
        lines.append(f"  浓度范围：{dev.get('concentration', device.get('concentration', '1-30 wt%'))}")
        lines.append(f"  对照组：{', '.join(dev.get('comparisons', device.get('comparisons', [])))}")
        lines.append(f"  目标EQE：{dev.get('target_eqe', '>=5%')}")
        key_metrics = dev.get("key_metrics", device.get("key_metrics", []))
        if key_metrics:
            lines.append(f"  建议测试指标：{', '.join(key_metrics)}")
        lines.append("")

        lines.append("实施例6：代表化合物与对比例效果对比表(用于实验设计)\n")
        lines.append(format_effect_table(effect_rows))
        lines.append("\n说明：对比例数值为基于结构/能级趋势的预估，用于实验设计与权利要求支持性规划。")

        return "\n".join(lines), traces

    def _gen_abstract(self, case):
        parsed = case.parsed
        comp = parsed.get("computed_summary", {})
        role_pred = case.role_prediction
        evidence = case.evidence_chain
        formula_summary = parsed.get("formula_summary", {}) or {}

        scaff = "、".join(s["name"] for s in parsed.get("scaffolds", [])) or "芳杂环"
        primary_role = role_pred.get("primary_role", "")
        mechanism = role_pred.get("mechanism", "")
        color = role_pred.get("color", "")
        de = comp.get("delta_est")
        T1 = comp.get("T1")
        f_val = comp.get("f")
        wl = comp.get("emission_wavelength_nm")
        lh = comp.get("Lambda_hole_eV"); le = comp.get("Lambda_electron_eV")

        parts = [f"本发明公开了一类以{scaff}为核心骨架的有机化合物及其制备方法和应用。"]
        if formula_summary.get("general_formula_draft"):
            parts.append(f"所述化合物可由{formula_summary.get('general_formula_label', '通式(I)')}表示。")

        if de is not None:
            if "tadf" in mechanism:
                parts.append(f"ΔEST为{de:.4f} eV，可实现高效热活化延迟荧光发射。")
            elif de > 0.5 and T1:
                parts.append(f"T1为{T1:.2f} eV，ΔEST为{de:.3f} eV，具有优异的三线态限域能力。")

        if wl:
            wlr = f"{max(280,wl-20):.0f}~{min(780,wl+20):.0f}"
            parts.append(f"发射波长位于{wlr} nm范围({color})。")

        if lh and le:
            parts.append(f"空穴/电子重组能分别为{lh:.3f}/{le:.3f} eV。")

        parts.append("本发明还提供了含有所述化合物的有机电致发光器件。")
        return "".join(parts)
