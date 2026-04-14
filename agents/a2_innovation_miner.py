"""
a2_innovation_miner.py — Agent 2: 创新点挖掘
==============================================
对标 AI-Scientist-v2 的 ideation 阶段。
基于Agent1的结构语义层 + Agent5的角色判断，生成候选创新点。
不直接写专利文案，而是输出结构化的创新点候选列表。

创新类型:
  IC-A: 骨架创新 (新型核心骨架或稀有骨架组合)
  IC-B: 取代基创新 (特定取代基组合带来新性能)
  IC-C: 性能耦合创新 (多性能同时优化)
  IC-D: 器件创新 (新用途/新器件结构)
  IC-E: 配体创新 (金属配合物的配体设计)
"""

from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase
from pipeline.semantic_summary import build_group_summary, build_formula_summary


class InnovationMiner(BaseAgent):
    name = "Agent2_InnovationMiner"

    def process(self, case: PatentCase) -> PatentCase:
        parsed = case.parsed
        role_pred = case.role_prediction
        # P2: 结构语义中间层（角色感知版）
        parsed["group_summary"] = build_group_summary(parsed, role_pred)
        parsed["formula_summary"] = build_formula_summary(parsed, role_pred)
        case.parsed = parsed

        comp = parsed.get("computed_summary", {})
        scaffolds = parsed.get("scaffolds", [])
        donors = parsed.get("donor_subs", [])
        acceptors = parsed.get("acceptor_subs", [])
        modifiers = parsed.get("modifiers", [])
        system = parsed.get("system_type", "organic")
        metal = parsed.get("metal_center")
        group_summary = parsed.get("group_summary", {}) or {}
        formula_summary = parsed.get("formula_summary", {}) or {}

        primary_role = role_pred.get("primary_role", "unknown")
        mechanism = role_pred.get("mechanism", "unknown")
        color = role_pred.get("color", "unknown")
        roles = role_pred.get("role_scores", {})
        scenes = role_pred.get("application_scenes", [])

        innovations = []
        ic_counter = 0

        def add_ic(ic_type, core_claim, support, risks=None, confidence=0.5):
            nonlocal ic_counter
            ic_counter += 1
            innovations.append({
                "id": f"IC-{ic_counter:02d}",
                "type": ic_type,
                "core_claim": core_claim,
                "support": support,
                "risks": risks or [],
                "confidence": round(confidence, 2),
            })

        # ═══════════════════════════════════════
        #  IC-A: 骨架创新
        # ═══════════════════════════════════════
        scaff_abbrs = [s["abbr"] for s in scaffolds]
        n_scaff = len(scaffolds)

        if n_scaff >= 3:
            names = "、".join(s["name"] for s in scaffolds[:4])
            add_ic("scaffold_novelty",
                   f"多杂环稠合骨架({names})的组合具有新颖性",
                   [f"包含{n_scaff}种杂环骨架的复杂稠合结构",
                    "多杂环稠合有利于增强分子刚性和热稳定性",
                    "稀有骨架组合在现有专利中出现频率低"],
                   ["需检索是否已有相同稠合模式的公开文献",
                    "合成难度可能较高"],
                   confidence=0.65)

        elif n_scaff >= 2:
            names = "+".join(s["abbr"] for s in scaffolds[:3])
            add_ic("scaffold_novelty",
                   f"基于{names}骨架组合的分子设计",
                   [f"双骨架组合提供结构多样性",
                    "骨架选择经计算验证可调控目标性能"],
                   ["需确认非常规取代"],
                   confidence=0.50)

        # 特殊骨架
        rare_scaffolds = {"BThd", "Pz", "PXZ", "PTZ", "B-het", "PO-het", "SBF", "Trp"}
        rare_found = [s for s in scaffolds if s["abbr"] in rare_scaffolds]
        if rare_found:
            for rs in rare_found:
                add_ic("scaffold_novelty",
                       f"以{rs['name']}为核心骨架的分子设计",
                       [f"{rs['name']}骨架在OLED领域具有独特的电子结构优势",
                        rs["desc"]],
                       ["需证明相比已知同类骨架材料的差异化优势"],
                       confidence=0.55)

        # ═══════════════════════════════════════
        #  IC-B: 取代基创新
        # ═══════════════════════════════════════
        if donors and acceptors:
            d_str = "/".join(d["abbr"] for d in donors)
            a_str = "/".join(a["abbr"] for a in acceptors)
            supports = [f"D({d_str})-A({a_str})取代基组合"]

            if comp.get("delta_est") is not None and comp["delta_est"] < 0.3:
                supports.append(f"ΔEST={comp['delta_est']:.4f} eV，验证了D-A设计策略的有效性")
            if comp.get("f") is not None and comp["f"] > 0.1:
                supports.append(f"振子强度f={comp['f']:.4f}，辐射跃迁允许")
            for s in group_summary.get("evidence_sentences", [])[:1]:
                supports.append(s)

            add_ic("substituent_combo",
                   f"通过{d_str}给电子基和{a_str}吸电子基的特定组合实现性能优化",
                   supports,
                   ["需对比无取代或单取代的对照分子",
                    "需排除常规D-A搭配"],
                   confidence=0.52)

        if modifiers:
            mod_str = "/".join(m["abbr"] for m in modifiers)
            supports = [f"{mod_str}修饰可调节能级、溶解性或热稳定性", "位置选择性修饰增加结构新颖性"]
            for s in group_summary.get("evidence_sentences", []):
                if "修饰" in s or "稳定" in s:
                    supports.append(s)
                    break
            add_ic("substituent_combo",
                   f"引入{mod_str}修饰基团进行性能微调",
                   supports,
                   ["需证明修饰效果非trivial"],
                   confidence=0.40)

        # P2新增: 通式变量化保护策略
        variable_sites = formula_summary.get("variable_sites", []) or []
        if len(variable_sites) >= 2:
            add_ic("formula_scope_design",
                   "构建通式(I)变量位点，支持系列化权利要求布局",
                   [formula_summary.get("claim_snippet", "通式变量定义用于扩展保护范围"),
                    "位点变量化有助于覆盖同系列结构并保持可实施边界"],
                   ["需结合近似通式检索，避免保护范围过宽"],
                   confidence=0.46)

        # ═══════════════════════════════════════
        #  IC-C: 性能耦合创新
        # ═══════════════════════════════════════
        performance_merits = []
        T1 = comp.get("T1")
        de = comp.get("delta_est")
        lh = comp.get("Lambda_hole_eV")
        le = comp.get("Lambda_electron_eV")
        f_val = comp.get("f")

        if T1 is not None and T1 > 2.5:
            performance_merits.append(f"高T1({T1:.2f} eV)→三线态限域")
        if de is not None and de < 0.2:
            performance_merits.append(f"小ΔEST({de:.4f} eV)→TADF效率")
        if lh is not None and lh < 0.18:
            performance_merits.append(f"低空穴重组能({lh:.3f} eV)→高迁移率")
        if le is not None and le < 0.22:
            performance_merits.append(f"低电子重组能({le:.3f} eV)→高迁移率")
        if f_val is not None and f_val > 0.3:
            performance_merits.append(f"高振子强度(f={f_val:.3f})→快辐射")

        if len(performance_merits) >= 2:
            add_ic("performance_coupling",
                   f"同时实现{'、'.join(performance_merits[:3])}的协同优化",
                   performance_merits,
                   ["需证明多性能同时优化非偶然",
                    "需对比例验证性能提升"],
                   confidence=0.60)

        # 主体+传输 双功能
        if roles.get("host", 0) > 0.4 and (roles.get("htm", 0) > 0.3 or roles.get("etm", 0) > 0.3):
            transport_type = "空穴传输" if roles.get("htm", 0) > roles.get("etm", 0) else "电子传输"
            add_ic("performance_coupling",
                   f"兼具主体功能和{transport_type}能力的双功能材料",
                   [f"主体评分={roles.get('host',0):.0%}",
                    f"{transport_type}评分={max(roles.get('htm',0), roles.get('etm',0)):.0%}",
                    "双功能材料可简化器件结构"],
                   ["需器件实验证明双功能效果"],
                   confidence=0.55)

        # ═══════════════════════════════════════
        #  IC-D: 器件/应用创新
        # ═══════════════════════════════════════
        wl = comp.get("emission_wavelength_nm")

        # UV应用
        if role_pred.get("emission_band") in ("uv", "near_uv"):
            add_ic("application_novelty",
                   f"作为紫外/近紫外发光材料(λ≈{wl:.0f}nm)的OLED应用" if wl else "紫外发光材料的OLED应用",
                   ["紫外OLED材料稀缺，市场需求增长",
                    "可应用于光固化、杀菌、荧光检测等领域"],
                   ["紫外OLED器件效率和寿命挑战"],
                   confidence=0.58)

        # 多角色应用
        multi_roles = [r for r, s in roles.items() if s > 0.4]
        if len(multi_roles) >= 3:
            add_ic("application_novelty",
                   f"一种多功能有机材料，可分别作为{'/'.join(multi_roles[:3])}使用",
                   [f"角色评分: " + ", ".join(f"{r}={roles[r]:.0%}" for r in multi_roles[:3]),
                    "一材多用降低OLED器件材料成本"],
                   ["各角色的器件性能需分别验证"],
                   confidence=0.48)

        # ═══════════════════════════════════════
        #  IC-E: 配体创新 (金属配合物)
        # ═══════════════════════════════════════
        if system in ("ir_complex", "pt_complex", "cu_complex", "metal_complex"):
            ligand_scaffolds = [s for s in scaffolds if s["abbr"] not in ("Ph", "BiPh", "Nap")]
            if ligand_scaffolds:
                lig_names = "、".join(s["name"] for s in ligand_scaffolds[:3])
                add_ic("ligand_design",
                       f"以{lig_names}为配体骨架的{metal[0]['name'] if metal else '金属'}配合物设计",
                       [f"配体选择决定金属配合物的发光颜色和效率",
                        f"本配体组合在{metal[0]['abbr'] if metal else '金属'}配合物中较少报道"],
                       ["需验证配位稳定性",
                        "需与经典配体(ppy/piq等)对比"],
                       confidence=0.55)

        # ── 尝试LLM增强创新点分析 ──
        try:
            from pipeline.llm_helper import llm_generate_innovation_analysis
            llm_innovations = llm_generate_innovation_analysis(parsed, role_pred)
            if llm_innovations:
                for li in llm_innovations:
                    ic_counter += 1
                    li["id"] = f"IC-{ic_counter:02d}"
                    li["method"] = "llm"
                    if "confidence" not in li:
                        li["confidence"] = 0.5
                    innovations.append(li)
                case.log(self.name, f"LLM补充{len(llm_innovations)}个创新点")
        except Exception:
            pass  # LLM不可用时静默跳过

        # ── 排序: 按confidence降序 ──
        innovations.sort(key=lambda x: -x["confidence"])

        case.innovations = innovations
        case.log(self.name,
                 f"生成{len(innovations)}个创新点候选, "
                 f"P2:基团总结{len(group_summary.get('property_impacts', []))}条, "
                 f"通式变量位点{len(variable_sites)}个")
        return case
