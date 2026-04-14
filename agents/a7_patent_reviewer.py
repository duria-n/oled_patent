"""
a7_patent_reviewer.py — Agent 7: 三角色专利审查
================================================
对标 AI-Scientist-v2 的 reviewer 阶段。
三个独立视角审查专利文书质量：
  Reviewer-A: 专利性 (新颖性/创造性风险)
  Reviewer-B: 支持性 (证据是否支撑权利要求)
  Reviewer-C: 文书质量 (名词一致/通式自洽/实施例呼应)
"""

from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase


class PatentReviewer(BaseAgent):
    name = "Agent7_PatentReviewer"
    TRACE_SCHEMA_EXPECTED = "sentence_trace.v1"

    def process(self, case: PatentCase) -> PatentCase:
        parsed = case.parsed
        role_pred = case.role_prediction
        innovations = case.innovations
        evidence = case.evidence_chain
        draft = case.draft

        review_a = self._review_patentability(case)
        review_b = self._review_supportability(case)
        review_c = self._review_quality(case)

        # 综合评分
        all_issues = review_a["issues"] + review_b["issues"] + review_c["issues"]
        fatal = [i for i in all_issues if i["severity"] == "fatal"]
        moderate = [i for i in all_issues if i["severity"] == "moderate"]
        optional = [i for i in all_issues if i["severity"] == "optional"]

        # 0-100分
        score = 100
        score -= len(fatal) * 20
        score -= len(moderate) * 8
        score -= len(optional) * 2
        score = max(0, min(100, score))

        if score >= 80: grade = "A — 可直接提交"
        elif score >= 60: grade = "B — 修改后可提交"
        elif score >= 40: grade = "C — 需大幅修改"
        else: grade = "D — 建议重新评估"

        case.review = {
            "reviewer_a": review_a,
            "reviewer_b": review_b,
            "reviewer_c": review_c,
            "summary": {
                "score": score,
                "grade": grade,
                "fatal_count": len(fatal),
                "moderate_count": len(moderate),
                "optional_count": len(optional),
                "fatal_issues": [i["description"] for i in fatal],
                "key_recommendations": self._top_recommendations(all_issues),
            }
        }

        case.log(self.name,
                 f"审查完成: {score}分({grade}), "
                 f"致命{len(fatal)}/中度{len(moderate)}/建议{len(optional)}")
        return case

    # ═══════════════════════════════════════
    #  Reviewer-A: 专利性审查
    # ═══════════════════════════════════════
    def _review_patentability(self, case):
        issues = []
        innovations = case.innovations
        evidence = case.evidence_chain
        parsed = case.parsed
        role_pred = case.role_prediction

        # A1. 创新点数量和质量
        if not innovations:
            issues.append({"severity": "fatal", "category": "patentability",
                           "description": "未生成任何创新点候选，无法构建专利保护"})
        else:
            high_conf = [ic for ic in innovations if ic["confidence"] >= 0.6]
            if not high_conf:
                issues.append({"severity": "moderate", "category": "patentability",
                               "description": f"所有{len(innovations)}个创新点的置信度均低于60%，建议加强差异化论证"})

        # A2. 骨架新颖性
        scaffolds = parsed.get("scaffolds", [])
        common_scaffolds = {"Cz", "Ph", "BiPh", "Nap", "Fl"}
        all_common = all(s["abbr"] in common_scaffolds for s in scaffolds)
        if all_common and scaffolds:
            issues.append({"severity": "moderate", "category": "patentability",
                           "description": "所有骨架均为常见骨架(咔唑/苯环/芴等)，新颖性风险较高，建议强调取代基组合或性能创新"})

        # A3. 是否仅是常规取代
        donors = parsed.get("donor_subs", [])
        acceptors = parsed.get("acceptor_subs", [])
        if not donors and not acceptors and len(scaffolds) <= 1:
            issues.append({"severity": "moderate", "category": "patentability",
                           "description": "无取代基修饰且仅有单一骨架，可能被视为常规化合物"})

        # A4. 是否有意外技术效果
        effects = evidence.get("technical_effect", [])
        high_effects = [e for e in effects if e.get("confidence") == "high"]
        if not high_effects:
            issues.append({"severity": "moderate", "category": "patentability",
                           "description": "缺少高置信度的技术效果证据，创造性论证可能不足"})

        # A5. 与现有技术的区分
        if role_pred.get("primary_role") == "generic_oled_material":
            issues.append({"severity": "moderate", "category": "patentability",
                           "description": "材料角色不明确(generic)，难以构建针对性的发明点"})

        return {"reviewer": "A-专利性", "issues": issues,
                "summary": f"发现{len(issues)}个专利性问题"}

    # ═══════════════════════════════════════
    #  Reviewer-B: 支持性审查
    # ═══════════════════════════════════════
    def _review_supportability(self, case):
        issues = []
        evidence = case.evidence_chain
        draft = case.draft
        claims = draft.get("claims", [])
        comp = case.parsed.get("computed_summary", {})

        # B1. 数据缺口检查
        gaps = evidence.get("data_gaps", [])
        critical_gaps = [g for g in gaps if g["importance"] == "critical"]
        if critical_gaps:
            for g in critical_gaps:
                issues.append({"severity": "fatal", "category": "supportability",
                               "description": f"关键数据缺失: {g['field']} — {g['reason']}"})

        high_gaps = [g for g in gaps if g["importance"] == "high"]
        if high_gaps:
            for g in high_gaps:
                issues.append({"severity": "moderate", "category": "supportability",
                               "description": f"重要数据缺失: {g['field']} — {g['reason']}"})

        # B2. 权利要求vs证据
        effects = evidence.get("technical_effect", [])
        low_conf_effects = [e for e in effects if e.get("confidence") == "low"]
        if low_conf_effects:
            issues.append({"severity": "moderate", "category": "supportability",
                           "description": f"{len(low_conf_effects)}个技术效果为低置信度推断，"
                                          "如写入权利要求需补充实验数据"})

        # B3. 权利要求范围
        if claims:
            c1 = claims[0]
            # 检查独权是否过宽
            if "HOMO" not in c1 and "T1" not in c1 and "ΔEST" not in c1 and "f " not in c1:
                issues.append({"severity": "optional", "category": "supportability",
                               "description": "独立权利要求1缺少性能限定(HOMO/T1/ΔEST等)，可能范围过宽"})

        # B4. 实施例充分性
        embodiment = draft.get("embodiment", "")
        if "[补充" in embodiment or "[根据" in embodiment:
            placeholder_count = embodiment.count("[补充") + embodiment.count("[根据")
            issues.append({"severity": "moderate", "category": "supportability",
                           "description": f"实施例中有{placeholder_count}处待补充内容(合成路线/光谱/器件数据)"})

        # B5. 仅有计算数据无实验
        exp = case.input.get("experimental", {})
        has_any_exp = any(v is not None for v in exp.values())
        if not has_any_exp:
            issues.append({"severity": "moderate", "category": "supportability",
                           "description": "当前仅有计算数据，无实验验证数据。专利审查中实验数据权重更高"})

        # B6. P4句子级溯源一致性检查
        sentence_trace = (draft.get("sentence_trace", {}) or {})
        trace_schema = str(sentence_trace.get("schema_version", "") or "").strip()
        claim_trace = sentence_trace.get("claims", []) or []
        inv_trace = sentence_trace.get("invention", []) or []
        emb_trace = sentence_trace.get("embodiment", []) or []

        if claims and not trace_schema:
            issues.append({
                "severity": "optional",
                "category": "supportability",
                "description": "P4句子溯源缺少schema_version，建议统一为sentence_trace.v1"
            })
        elif trace_schema != self.TRACE_SCHEMA_EXPECTED:
            issues.append({
                "severity": "optional",
                "category": "supportability",
                "description": f"P4句子溯源schema_version={trace_schema}，期望{self.TRACE_SCHEMA_EXPECTED}"
            })

        if claims and not claim_trace:
            issues.append({
                "severity": "fatal",
                "category": "supportability",
                "description": "权利要求已生成，但缺少P4句子级溯源(claim_trace)"
            })
        elif claim_trace and len(claim_trace) != len(claims):
            issues.append({
                "severity": "moderate",
                "category": "supportability",
                "description": f"claim_trace条目数({len(claim_trace)})与权利要求数({len(claims)})不一致"
            })

        if claims and (not inv_trace or not emb_trace):
            issues.append({
                "severity": "optional",
                "category": "supportability",
                "description": "P4句子溯源未覆盖发明内容或实施例，建议补全端到端证据链"
            })

        evidence_map = {}
        for sec in ("structure", "property", "technical_effect"):
            for e in (evidence.get(sec, []) or []):
                eid = (e or {}).get("evidence_id")
                if eid:
                    evidence_map[eid] = e

        for ct in claim_trace:
            try:
                claim_no = int(ct.get("claim_no") or 0)
            except (TypeError, ValueError):
                claim_no = 0
            if claim_no <= 0:
                try:
                    claim_no = int(ct.get("sentence_no") or 0)
                except (TypeError, ValueError):
                    claim_no = 0
            eids = [x for x in (ct.get("evidence_ids") or []) if x]
            source_types = []
            raw_source_types = ct.get("source_types")
            if isinstance(raw_source_types, (list, tuple, set)):
                source_types.extend(raw_source_types)
            elif raw_source_types:
                source_types.append(raw_source_types)
            if ct.get("source_type"):
                source_types.append(ct.get("source_type"))
            source_types = sorted({
                str(x).strip().lower()
                for x in source_types
                if str(x or "").strip()
            })

            # 对核心化合物性能限定权利要求要求必须有证据ID
            if claim_no and claim_no <= 5 and not eids:
                issues.append({
                    "severity": "moderate",
                    "category": "supportability",
                    "description": f"权利要求{claim_no}缺少证据绑定(evidence_id)"
                })
                continue

            if eids and not source_types:
                issues.append({
                    "severity": "optional",
                    "category": "supportability",
                    "description": f"权利要求{claim_no}已绑定证据，但未标注source_types"
                })

            for eid in eids:
                rec = evidence_map.get(eid)
                if rec is None:
                    issues.append({
                        "severity": "fatal",
                        "category": "supportability",
                        "description": f"权利要求{claim_no}引用了不存在的evidence_id: {eid}"
                    })
                    continue

                allowed = rec.get("allowed_sections") or []
                conf = str(rec.get("confidence", "medium")).lower()
                if "claims" not in allowed:
                    issues.append({
                        "severity": "fatal",
                        "category": "supportability",
                        "description": f"权利要求{claim_no}引用证据{eid}不允许用于claims段落"
                    })
                if conf == "low":
                    issues.append({
                        "severity": "fatal",
                        "category": "supportability",
                        "description": f"权利要求{claim_no}引用低置信度证据{eid}，不满足P4约束"
                    })

        return {"reviewer": "B-支持性", "issues": issues,
                "summary": f"发现{len(issues)}个支持性问题"}

    # ═══════════════════════════════════════
    #  Reviewer-C: 文书质量审查
    # ═══════════════════════════════════════
    def _review_quality(self, case):
        issues = []
        draft = case.draft
        parsed = case.parsed
        claims = draft.get("claims", [])

        # C1. 标题与内容一致性
        title = draft.get("title", "")
        scaff_names = [s["name"] for s in parsed.get("scaffolds", [])]
        for sn in scaff_names[:2]:
            if sn not in title and sn not in draft.get("abstract", ""):
                issues.append({"severity": "optional", "category": "quality",
                               "description": f"骨架'{sn}'在标题/摘要中未提及，建议保持一致"})
                break

        # C2. 权利要求层级
        if len(claims) < 6:
            issues.append({"severity": "optional", "category": "quality",
                           "description": f"权利要求仅{len(claims)}条，建议补充至8-15条以增强保护"})

        # C3. 背景技术关联性
        bg = draft.get("bgArt", "")
        mechanism = case.role_prediction.get("mechanism", "")
        if "tadf" in mechanism.lower() and "TADF" not in bg and "延迟荧光" not in bg:
            issues.append({"severity": "moderate", "category": "quality",
                           "description": "发光机制为TADF但背景技术未提及TADF，模板选择可能有误"})

        # C4. 数值一致性
        comp = parsed.get("computed_summary", {})
        abstract = draft.get("abstract", "")
        de = comp.get("delta_est")
        if de is not None:
            de_str = f"{de:.4f}"
            if de_str not in abstract and f"{de:.3f}" not in abstract:
                pass  # 摘要中简化了数值是可接受的

        # C5. 发明内容与权利要求呼应
        invention = draft.get("invention", "")
        if claims and "T1" in claims[0] and "T1" not in invention:
            issues.append({"severity": "optional", "category": "quality",
                           "description": "权利要求中提及T1但发明内容中未论述，建议补充"})

        return {"reviewer": "C-文书质量", "issues": issues,
                "summary": f"发现{len(issues)}个质量问题"}

    def _top_recommendations(self, all_issues):
        """提取最重要的改进建议"""
        recs = []
        fatal = [i for i in all_issues if i["severity"] == "fatal"]
        moderate = [i for i in all_issues if i["severity"] == "moderate"]

        if fatal:
            recs.append(f"【紧急】{len(fatal)}个致命问题必须解决: " + "; ".join(i["description"][:30]+"..." for i in fatal[:3]))
        if moderate:
            recs.append(f"【重要】{len(moderate)}个中度问题建议修改")

        # 通用建议
        cat_counts = {}
        for i in all_issues:
            cat = i.get("category", "other")
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        worst_cat = max(cat_counts, key=cat_counts.get) if cat_counts else None
        if worst_cat:
            cat_names = {"patentability": "专利性", "supportability": "支持性", "quality": "文书质量"}
            recs.append(f"【重点】{cat_names.get(worst_cat, worst_cat)}方面问题最多({cat_counts[worst_cat]}个)，建议优先处理")

        return recs
