"""
a4_evidence_builder.py — Agent 4: 证据链构建
=============================================
对标 AI-Scientist-v2 的实验结果分析→写作中间层。
构建"结构特征 → 计算性质 → 技术效果"三层证据链。
关键约束: 强制区分 high/medium/low 三级可信度。
"""

from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase


class EvidenceBuilder(BaseAgent):
    name = "Agent4_EvidenceBuilder"

    @staticmethod
    def _infer_source_type(source: str) -> str:
        s = str(source or "")
        s_low = s.lower()
        if "dft" in s_low:
            return "dft"
        if "rdkit" in s_low or "smarts" in s_low or "smiles" in s_low:
            return "rdkit"
        if "prior" in s_low:
            return "prior_art"
        if "llm" in s_low:
            return "llm_inference"
        return "rule"

    @staticmethod
    def _default_allowed_sections(level: str, confidence: str) -> list:
        if level == "L1":
            return ["background", "invention", "claims", "embodiment"]
        if level == "L2":
            return ["invention", "claims", "embodiment"] if confidence == "high" else ["invention", "embodiment"]
        # L3技术效果对claims更严格，low/medium默认不进入claims
        return ["invention", "claims", "embodiment"] if confidence == "high" else ["invention", "embodiment"]

    @staticmethod
    def _infer_support_span(entry: dict) -> list:
        spans = []
        for x in entry.get("supported_by", []) or []:
            t = str(x).strip()
            if t:
                spans.append(t)
        if "value" in entry:
            unit = str(entry.get("unit", "")).strip()
            val = entry.get("value")
            spans.append(f"value={val}{(' ' + unit) if unit else ''}")
        src = str(entry.get("source", "")).strip()
        if src:
            spans.append(src)
        # 去重且保持顺序
        out = []
        seen = set()
        for s in spans:
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
        return out[:4]

    def _enrich_evidence(self, entries: list, level: str) -> list:
        out = []
        for i, e in enumerate(entries or [], start=1):
            rec = dict(e or {})
            rec["evidence_id"] = rec.get("evidence_id") or f"E-{level}-{i:03d}"
            rec["level"] = level
            rec["source_type"] = rec.get("source_type") or self._infer_source_type(rec.get("source", ""))
            rec["support_span"] = rec.get("support_span") or self._infer_support_span(rec)
            rec["allowed_sections"] = rec.get("allowed_sections") or self._default_allowed_sections(
                level, str(rec.get("confidence", "medium"))
            )
            # low证据默认不允许进入claim
            if str(rec.get("confidence", "")).lower() == "low" and "claims" in rec["allowed_sections"]:
                rec["allowed_sections"] = [x for x in rec["allowed_sections"] if x != "claims"]
            out.append(rec)
        return out

    def process(self, case: PatentCase) -> PatentCase:
        parsed = case.parsed
        role_pred = case.role_prediction
        comp = parsed.get("computed_summary", {})
        scaffolds = parsed.get("scaffolds", [])
        donors = parsed.get("donor_subs", [])
        acceptors = parsed.get("acceptor_subs", [])
        modifiers = parsed.get("modifiers", [])
        system = parsed.get("system_type", "organic")
        mol_desc = parsed.get("mol_descriptors", {})

        mechanism = role_pred.get("mechanism", "unknown")
        primary_role = role_pred.get("primary_role", "unknown")
        roles = role_pred.get("role_scores", {})

        # 三层证据
        structure_evidence = []   # L1: 结构特征
        property_evidence = []    # L2: 计算性质
        effect_evidence = []      # L3: 技术效果
        data_gaps = []            # 需要补充的数据

        # ═══════════════════════════════
        #  L1: 结构特征 (high confidence — 来自RDKit/SMILES直接解析)
        # ═══════════════════════════════

        # 骨架特征
        if scaffolds:
            names = "、".join(s["name"] for s in scaffolds[:4])
            structure_evidence.append({
                "claim": f"以{names}为核心骨架的稠环分子",
                "confidence": "high",
                "source": "RDKit/SMARTS子结构匹配",
            })

        if len(scaffolds) >= 2:
            structure_evidence.append({
                "claim": f"多杂环稠合结构({len(scaffolds)}种骨架)增强分子刚性",
                "confidence": "high",
                "source": "分子拓扑分析",
            })

        # D-A结构
        if donors and acceptors:
            structure_evidence.append({
                "claim": f"给电子({'/'.join(d['abbr'] for d in donors)})与吸电子({'/'.join(a['abbr'] for a in acceptors)})基团形成D-A结构",
                "confidence": "high",
                "source": "子结构匹配",
            })

        # 修饰基
        if modifiers:
            for m in modifiers:
                structure_evidence.append({
                    "claim": f"引入{m['name']}修饰基团({m.get('count',1)}个)",
                    "confidence": "high",
                    "source": "子结构匹配",
                })

        # 分子大小
        ha = mol_desc.get("heavy_atom_count")
        mw = mol_desc.get("mol_weight")
        if ha and ha > 40:
            structure_evidence.append({
                "claim": f"大分子体系({ha}个重原子{', MW='+str(mw) if mw else ''})，有利于热稳定性",
                "confidence": "high",
                "source": "分子描述符",
            })

        # 非平面/扭曲 (基于D-A或螺环)
        has_twist = bool(donors and acceptors) or any(s["abbr"] in ("SBF", "PXZ", "PTZ", "DMAC") for s in scaffolds)
        if has_twist:
            structure_evidence.append({
                "claim": "分子结构具有非平面扭曲构型，有利于抑制分子间π-π堆积",
                "confidence": "medium",
                "source": "基于D-A结构或螺环骨架的推断(需DFT优化构型验证)",
            })

        # 金属配合物
        metal = parsed.get("metal_center")
        if metal:
            structure_evidence.append({
                "claim": f"含{metal[0]['name']}({metal[0]['abbr']})金属中心的配位化合物",
                "confidence": "high",
                "source": "SMILES解析",
            })

        # ═══════════════════════════════
        #  L2: 计算性质 (confidence取决于数据来源)
        # ═══════════════════════════════

        HOMO = comp.get("HOMO"); LUMO = comp.get("LUMO")
        S1 = comp.get("S1"); T1 = comp.get("T1")
        de = comp.get("delta_est")
        f_val = comp.get("f")
        lh = comp.get("Lambda_hole_eV"); le = comp.get("Lambda_electron_eV")
        wl = comp.get("emission_wavelength_nm")
        gap = comp.get("homo_lumo_gap")

        if HOMO is not None:
            property_evidence.append({
                "claim": f"HOMO能级为{HOMO:.3f} eV",
                "confidence": "high",
                "source": "DFT计算",
                "value": HOMO, "unit": "eV",
            })
        if LUMO is not None:
            property_evidence.append({
                "claim": f"LUMO能级为{LUMO:.3f} eV",
                "confidence": "high",
                "source": "DFT计算",
                "value": LUMO, "unit": "eV",
            })
        if gap is not None:
            property_evidence.append({
                "claim": f"HOMO-LUMO能隙为{gap:.3f} eV" + (" (宽带隙材料)" if gap > 3.5 else ""),
                "confidence": "high",
                "source": "DFT计算",
                "value": gap, "unit": "eV",
            })
        if de is not None:
            property_evidence.append({
                "claim": f"单-三线态能隙ΔEST为{de:.4f} eV" + (" (满足TADF条件)" if de < 0.3 else " (大能隙)" if de > 0.5 else ""),
                "confidence": "high",
                "source": "TD-DFT计算",
                "value": de, "unit": "eV",
            })
        if T1 is not None:
            property_evidence.append({
                "claim": f"三线态能级T1为{T1:.3f} eV" + (" (可限域蓝光掺杂剂)" if T1 > 2.5 else ""),
                "confidence": "high",
                "source": "TD-DFT计算",
                "value": T1, "unit": "eV",
            })
        if f_val is not None:
            property_evidence.append({
                "claim": f"振子强度f为{f_val:.4f}" + (" (跃迁允许)" if f_val > 0.1 else " (弱跃迁/暗态)" if f_val < 0.01 else ""),
                "confidence": "high",
                "source": "TD-DFT计算",
                "value": f_val,
            })
        if lh is not None:
            property_evidence.append({
                "claim": f"空穴重组能λ_h为{lh:.4f} eV" + (" (有利于空穴传输)" if lh < 0.2 else ""),
                "confidence": "high",
                "source": "DFT计算",
                "value": lh, "unit": "eV",
            })
        if le is not None:
            property_evidence.append({
                "claim": f"电子重组能λ_e为{le:.4f} eV" + (" (有利于电子传输)" if le < 0.25 else ""),
                "confidence": "high",
                "source": "DFT计算",
                "value": le, "unit": "eV",
            })
        if wl is not None:
            property_evidence.append({
                "claim": f"预计发射波长约{wl:.0f} nm ({role_pred.get('color', '?')})",
                "confidence": "medium",
                "source": "基于S1垂直激发能估算(实际发射可能红移)",
                "value": wl, "unit": "nm",
            })

        # ═══════════════════════════════
        #  L3: 技术效果 (confidence根据证据链强度)
        # ═══════════════════════════════

        # TADF效果
        if "tadf" in mechanism:
            conf = "high" if de is not None and de < 0.15 else "medium"
            effect_evidence.append({
                "claim": "可实现热活化延迟荧光(TADF)发射，理论激子利用率接近100%",
                "confidence": conf,
                "requires": "瞬态PL(延迟组分)、变温PL验证" if conf != "high" else None,
                "supported_by": [f"ΔEST={de:.4f} eV" if de else "D-A结构"],
            })

        # 主体限域效果
        if roles.get("host", 0) > 0.4 and T1 is not None:
            conf = "high" if T1 > 2.8 else "medium"
            effect_evidence.append({
                "claim": f"可作为OLED主体材料，对{'蓝光' if T1 > 2.5 else '绿光'}掺杂剂具有良好的三线态限域能力",
                "confidence": conf,
                "supported_by": [f"T1={T1:.2f} eV"],
                "requires": "器件EQE/效率滚降数据验证" if conf != "high" else None,
            })

        # 传输效果
        if roles.get("htm", 0) > 0.4 and lh is not None:
            effect_evidence.append({
                "claim": f"空穴传输能力优异(λ_h={lh:.3f} eV)",
                "confidence": "medium",
                "supported_by": [f"低重组能λ_h={lh:.3f} eV"],
                "requires": "空穴迁移率实测数据",
            })
        if roles.get("etm", 0) > 0.4 and le is not None:
            effect_evidence.append({
                "claim": f"电子传输能力良好(λ_e={le:.3f} eV)",
                "confidence": "medium",
                "supported_by": [f"低重组能λ_e={le:.3f} eV"],
                "requires": "电子迁移率实测数据",
            })
        if roles.get("bipolar_host", 0) > 0.4 and lh is not None and le is not None:
            effect_evidence.append({
                "claim": f"双极传输特性(λ_h={lh:.3f}, λ_e={le:.3f} eV)有利于载流子平衡",
                "confidence": "medium",
                "supported_by": ["空穴和电子重组能均较低且接近"],
                "requires": "双载流子器件验证",
            })

        # 紫外发光效果
        if role_pred.get("emission_band") in ("uv", "near_uv") and wl:
            effect_evidence.append({
                "claim": f"可实现紫外/近紫外发射(≈{wl:.0f} nm)，适用于UV-OLED等特殊应用",
                "confidence": "medium",
                "supported_by": [f"S1={S1:.3f} eV → 宽带隙" if S1 else "宽带隙"],
                "requires": "UV-PL光谱和PLQY实测",
            })

        # 磷光效果
        if "phosphor" in mechanism:
            effect_evidence.append({
                "claim": "利用重金属强自旋轨道耦合实现高效磷光发射",
                "confidence": "high" if metal else "medium",
                "supported_by": [f"含{metal[0]['abbr']}金属中心" if metal else "推测"],
            })

        # 热稳定性
        if ha and ha > 50:
            effect_evidence.append({
                "claim": "大分子刚性结构预期具有良好的热稳定性(高Td)",
                "confidence": "low",
                "requires": "TGA/DSC热分析数据",
                "supported_by": [f"重原子数={ha}，多稠环结构"],
            })

        # 能级匹配
        if HOMO is not None and LUMO is not None:
            if -5.8 <= HOMO <= -5.2:
                effect_evidence.append({
                    "claim": f"HOMO能级({HOMO:.2f} eV)与常用空穴传输层材料能级匹配，有利于降低空穴注入势垒",
                    "confidence": "medium",
                    "supported_by": [f"HOMO={HOMO:.2f} eV"],
                })

        # ── 数据缺口分析 ──
        if S1 is None or T1 is None:
            data_gaps.append({"field": "S1/T1", "importance": "critical", "reason": "无法判断发光机制和ΔEST"})
        if f_val is None:
            data_gaps.append({"field": "振子强度f", "importance": "high", "reason": "无法评估辐射跃迁速率"})
        if lh is None or le is None:
            data_gaps.append({"field": "重组能λ_h/λ_e", "importance": "medium", "reason": "无法评估载流子传输能力"})

        # 实验数据缺口
        exp = case.input.get("experimental", {})
        if not exp.get("PLQY"):
            data_gaps.append({"field": "PLQY", "importance": "high", "reason": "发光效率核心指标"})
        if not exp.get("EQE"):
            data_gaps.append({"field": "器件EQE", "importance": "high", "reason": "器件性能核心指标"})
        if "tadf" in mechanism and not exp.get("lifetime_ns"):
            data_gaps.append({"field": "瞬态PL寿命", "importance": "critical", "reason": "确认TADF延迟荧光组分"})

        # ── 整体可信度评估 ──
        high_count = sum(1 for e in (structure_evidence + property_evidence + effect_evidence) if e.get("confidence") == "high")
        med_count = sum(1 for e in (structure_evidence + property_evidence + effect_evidence) if e.get("confidence") == "medium")
        low_count = sum(1 for e in (structure_evidence + property_evidence + effect_evidence) if e.get("confidence") == "low")
        total = high_count + med_count + low_count

        overall_confidence = {
            "structure_to_property": "high" if len(property_evidence) >= 3 else "medium",
            "property_to_effect": "high" if high_count >= 3 and low_count == 0 else "medium" if med_count >= 2 else "low",
            "evidence_completeness": f"{high_count}high/{med_count}medium/{low_count}low (共{total}条)",
            "data_gaps_count": len(data_gaps),
            "critical_gaps": [g["field"] for g in data_gaps if g["importance"] == "critical"],
        }

        # P4: 证据对象标准化（id/source_type/support_span/allowed_sections）
        structure_evidence = self._enrich_evidence(structure_evidence, "L1")
        property_evidence = self._enrich_evidence(property_evidence, "L2")
        effect_evidence = self._enrich_evidence(effect_evidence, "L3")

        case.evidence_chain = {
            "structure": structure_evidence,
            "property": property_evidence,
            "technical_effect": effect_evidence,
            "data_gaps": data_gaps,
            "overall_confidence": overall_confidence,
            "schema_version": "evidence_chain.v2",
        }

        case.log(self.name,
                 f"证据链: {len(structure_evidence)}结构 + {len(property_evidence)}性质 + "
                 f"{len(effect_evidence)}效果, 缺口{len(data_gaps)}个, "
                 f"P4溯源ID={len(structure_evidence)+len(property_evidence)+len(effect_evidence)}")
        return case
