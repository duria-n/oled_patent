"""
a5_role_classifier.py — Agent 5: 材料角色与应用场景判断
======================================================
基于Agent1的结构解析 + 计算数据，判断分子的"材料角色"和"应用场景"。
每个分子可获得多个角色的概率分，不强制单一分类。

覆盖角色:
  emitter_tadf / emitter_phosphor / emitter_fluor / emitter_mr
  host / htm / etm / hbl / ebl
  bipolar_host / exciton_blocker
  uv_emitter / nir_emitter
  perovskite_emitter
  sensitizer / assistant_dopant
"""

from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase


class RoleClassifier(BaseAgent):
    name = "Agent5_RoleClassifier"

    def process(self, case: PatentCase) -> PatentCase:
        parsed = case.parsed
        comp = parsed.get("computed_summary", {})
        system = parsed.get("system_type", "organic")
        scaffolds = parsed.get("scaffolds", [])
        donors = parsed.get("donor_subs", [])
        acceptors = parsed.get("acceptor_subs", [])
        metal = parsed.get("metal_center")
        perov = parsed.get("perovskite", {})

        # 提取关键数值
        S1 = comp.get("S1")
        T1 = comp.get("T1")
        de = comp.get("delta_est")
        f = comp.get("f")
        HOMO = comp.get("HOMO")
        LUMO = comp.get("LUMO")
        gap = comp.get("homo_lumo_gap")
        wl = comp.get("emission_wavelength_nm")
        lh = comp.get("Lambda_hole_eV")
        le = comp.get("Lambda_electron_eV")
        lr = comp.get("lambda_ratio")

        roles = {}      # role -> probability score (0-1)
        reasons = []    # 判断理由
        scenes = []     # 应用场景
        mechanism = "unknown"
        color = "unknown"
        emission_band = "unknown"

        # ═══════════════════════════════
        #  A. 发光机制判断
        # ═══════════════════════════════

        # A1. 钙钛矿体系
        if perov.get("is_perovskite"):
            mechanism = "perovskite_emission"
            roles["perovskite_emitter"] = 0.85
            reasons.append("钙钛矿体系 → 钙钛矿发光")
            scenes.append("PeLED发光材料")

        # A2. 金属配合物 → 磷光
        elif system in ("ir_complex", "pt_complex", "metal_complex"):
            mechanism = "phosphorescence"
            roles["emitter_phosphor"] = 0.88
            metal_name = metal[0]['abbr'] if metal and len(metal) > 0 else "?"
            reasons.append(f"含{metal_name}金属中心 → 磷光发射")
            scenes.append("磷光OLED发光层掺杂剂")
            # Cu-TADF特殊处理
            if system == "cu_complex":
                mechanism = "cu_tadf"
                roles["emitter_phosphor"] = 0.50
                roles["emitter_tadf"] = 0.65
                reasons.append("Cu配合物可能具有TADF特性")

        # A3. 有机小分子
        elif system == "organic":
            # ── TADF判断 ──
            if de is not None:
                if de <= 0.08:
                    if f is not None and f < 0.005:
                        mechanism = "tadf_dark_risk"
                        roles["emitter_tadf"] = 0.55
                        reasons.append(f"ΔEST={de:.4f} eV极小但f={f:.5f}极低 → TADF暗态风险")
                    else:
                        mechanism = "tadf_strong"
                        roles["emitter_tadf"] = 0.92
                        reasons.append(f"ΔEST={de:.4f} eV ≤ 0.08 → 强TADF")
                elif de <= 0.20:
                    mechanism = "tadf"
                    roles["emitter_tadf"] = 0.80
                    reasons.append(f"ΔEST={de:.4f} eV ≤ 0.20 → TADF候选")
                elif de <= 0.35:
                    if f is not None and f > 0.15:
                        mechanism = "fluorescence_hlct"
                        roles["emitter_fluor"] = 0.60
                        roles["emitter_tadf"] = 0.25
                        reasons.append(f"ΔEST={de:.4f} eV, f={f:.3f} → 荧光/HLCT")
                    else:
                        mechanism = "tadf_boundary"
                        roles["emitter_tadf"] = 0.40
                        roles["emitter_fluor"] = 0.30
                        reasons.append(f"ΔEST={de:.4f} eV → TADF边界，需实验确认")
                elif de <= 0.6:
                    mechanism = "fluorescence"
                    roles["emitter_fluor"] = 0.70
                    reasons.append(f"ΔEST={de:.4f} eV > 0.35 → 常规荧光")
                else:
                    mechanism = "large_gap"
                    roles["host"] = 0.65
                    roles["emitter_fluor"] = 0.25
                    reasons.append(f"ΔEST={de:.3f} eV >> 0.3 → 大能隙，主体材料特征")
                    reasons.append("大ΔEST有利于三线态限域")
            else:
                # 无ΔEST数据
                if f is not None and f > 0.2:
                    mechanism = "fluorescence_inferred"
                    roles["emitter_fluor"] = 0.45
                    reasons.append("缺少T1数据，基于较高f暂推测荧光")
                else:
                    mechanism = "unknown"
                    reasons.append("缺少S1/T1数据，机制待定")

            # ── MR-TADF检测 (含硼杂环) ──
            if any(s["abbr"] in ("B-het",) for s in scaffolds):
                if de is not None and de < 0.3:
                    mechanism = "mr_tadf"
                    roles["emitter_mr"] = 0.75
                    roles["emitter_tadf"] = max(roles.get("emitter_tadf", 0), 0.60)
                    reasons.append("含硼杂环 + 小ΔEST → MR-TADF候选")

            # ── D-A结构辅助判断 (fix #9) ──
            has_da = bool(donors) and bool(acceptors)
            if has_da:
                d_names = "/".join(d["abbr"] for d in donors[:3])
                a_names = "/".join(a["abbr"] for a in acceptors[:3])
                reasons.append(f"D-A结构: {d_names} → {a_names}")
                # D-A结构增强TADF概率 (D-A型更容易形成CT态→小ΔEST)
                if "emitter_tadf" in roles and roles["emitter_tadf"] > 0.3:
                    roles["emitter_tadf"] = min(roles["emitter_tadf"] + 0.08, 0.95)
                    reasons.append("D-A结构增强CT态形成→TADF概率上调")
                # D-A结构也提示荧光可能是CT发射
                if mechanism in ("fluorescence", "fluorescence_hlct"):
                    reasons.append("D-A结构存在→可能为CT荧光")

        # ═══════════════════════════════
        #  B. 发射颜色/波段
        #  OLED专利标准: 只分红(R)/绿(G)/蓝(B)三色
        #  紫外/近红外是特殊波段，不是独立颜色
        # ═══════════════════════════════
        if wl is not None:
            if wl < 420:
                color = "蓝"
                emission_band = "blue"
                if wl < 380:
                    emission_band = "uv"  # 特殊波段标记，颜色仍归蓝
                    reasons.append(f"λ≈{wl:.0f} nm → 紫外波段(归入蓝光体系)")
                else:
                    reasons.append(f"λ≈{wl:.0f} nm → 深蓝光")
            elif wl < 500:
                color = "蓝"
                emission_band = "blue"
                reasons.append(f"λ≈{wl:.0f} nm → 蓝光")
            elif wl < 580:
                color = "绿"
                emission_band = "green"
                reasons.append(f"λ≈{wl:.0f} nm → 绿光")
            elif wl < 780:
                color = "红"
                emission_band = "red"
                reasons.append(f"λ≈{wl:.0f} nm → 红光")
            else:
                color = "红"
                emission_band = "nir"  # 特殊波段标记，颜色仍归红
                reasons.append(f"λ≈{wl:.0f} nm → 近红外波段(归入红光体系)")

        # ═══════════════════════════════
        #  C. 主体材料判断
        # ═══════════════════════════════
        if T1 is not None:
            if T1 > 2.8:
                roles["host"] = max(roles.get("host", 0), 0.75)
                reasons.append(f"T1={T1:.2f} eV > 2.8 → 优秀蓝光/UV主体候选")
                scenes.append(f"蓝光OLED主体材料 (T1={T1:.2f} eV)")
            elif T1 > 2.5:
                roles["host"] = max(roles.get("host", 0), 0.55)
                reasons.append(f"T1={T1:.2f} eV > 2.5 → 蓝光主体候选")
                scenes.append("蓝光主体材料候选")
            elif T1 > 2.0:
                roles["host"] = max(roles.get("host", 0), 0.35)
                scenes.append("绿光主体候选")

        # ═══════════════════════════════
        #  D. 载流子传输材料判断
        # ═══════════════════════════════
        if lh is not None and le is not None and le > 0:
            ratio = lh / le

            # 空穴传输
            if lh < 0.18 and ratio < 0.85:
                roles["htm"] = max(roles.get("htm", 0), 0.65)
                reasons.append(f"λ_h={lh:.3f} eV小, λ_h/λ_e={ratio:.2f} → 空穴传输候选")
                scenes.append("空穴传输层(HTL)候选")

            # 电子传输
            if le < 0.22 and ratio > 1.15:
                roles["etm"] = max(roles.get("etm", 0), 0.65)
                reasons.append(f"λ_e={le:.3f} eV小, λ_h/λ_e={ratio:.2f} → 电子传输候选")
                scenes.append("电子传输层(ETL)候选")

            # 双极传输
            if lh < 0.20 and le < 0.25 and 0.7 < ratio < 1.4:
                roles["bipolar_host"] = max(roles.get("bipolar_host", 0), 0.60)
                reasons.append(f"λ_h={lh:.3f}, λ_e={le:.3f} → 双极传输")
                scenes.append("双极传输主体候选")

        elif lh is not None and lh < 0.18:
            roles["htm"] = max(roles.get("htm", 0), 0.40)
            scenes.append("空穴传输材料候选(缺λ_e)")
        elif le is not None and le < 0.22:
            roles["etm"] = max(roles.get("etm", 0), 0.40)
            scenes.append("电子传输材料候选(缺λ_h)")

        # ═══════════════════════════════
        #  E. 阻挡层判断
        # ═══════════════════════════════
        if HOMO is not None:
            if HOMO < -5.9:
                roles["hbl"] = max(roles.get("hbl", 0), 0.45)
                reasons.append(f"深HOMO={HOMO:.2f} eV → 空穴阻挡层候选")
                scenes.append("空穴阻挡层(HBL)候选")
            elif -5.8 <= HOMO <= -5.2:
                reasons.append(f"HOMO={HOMO:.2f} eV 匹配常用HIL/HTL")

        if LUMO is not None:
            if LUMO > -1.8:
                roles["ebl"] = max(roles.get("ebl", 0), 0.45)
                reasons.append(f"浅LUMO={LUMO:.2f} eV → 电子阻挡层候选")
                scenes.append("电子阻挡层(EBL)候选")

        # ═══════════════════════════════
        #  F. 特殊场景
        # ═══════════════════════════════

        # UV发光
        if emission_band == "uv":
            # Fix #10: 根据f值和gap区分UV材料评分
            uv_score = 0.55
            if f is not None and f > 0.5:
                uv_score = 0.82
            elif f is not None and f > 0.1:
                uv_score = 0.72
            elif gap is not None and gap > 3.8:
                uv_score = 0.68
            roles["uv_emitter"] = max(roles.get("uv_emitter", 0), uv_score)
            scenes.append("紫外波段发光材料")
            if f is not None and f > 0.1:
                scenes.append("UV-OLED候选")
            scenes.append("光引发剂/荧光探针/生物标记候选")

        # NIR
        if emission_band == "nir":
            roles["nir_emitter"] = max(roles.get("nir_emitter", 0), 0.60)
            scenes.append("近红外发光材料")
            scenes.append("有机光电探测器候选")

        # 敏化剂 (TADF+大S1可作为辅助敏化剂)
        if "tadf" in mechanism and de is not None and de < 0.15:
            if S1 is not None and S1 > 2.8:
                roles["sensitizer"] = 0.40
                scenes.append("TADF敏化剂候选(辅助三线态转移)")

        # 发光场景细化
        if "emitter_tadf" in roles and roles["emitter_tadf"] > 0.5:
            scenes.insert(0, "TADF-OLED发光层掺杂剂")
            if emission_band == "blue":
                scenes.insert(1, "蓝光TADF发光体(高需求)")
        if "emitter_phosphor" in roles and roles["emitter_phosphor"] > 0.5:
            scenes.insert(0, "磷光OLED发光层掺杂剂")
        if "emitter_fluor" in roles and roles["emitter_fluor"] > 0.5:
            if f is not None and f > 0.3:
                scenes.append("高辐射速率荧光发光体")

        # 振子强度分析
        if f is not None:
            if f > 1.0:
                reasons.append(f"f={f:.4f} >> 1 → 极强跃迁")
            elif f > 0.3:
                reasons.append(f"f={f:.4f} > 0.3 → 跃迁允许，高辐射速率")
            elif f > 0.05:
                reasons.append(f"f={f:.4f} → 中等辐射")
            elif f > 0.005:
                reasons.append(f"f={f:.4f} → 弱跃迁(CT/禁阻)")
            else:
                reasons.append(f"f={f:.5f} ≈ 0 → 暗态/对称禁阻")

        # gap分析
        if gap is not None:
            reasons.append(f"HOMO-LUMO gap = {gap:.3f} eV" + (" (宽带隙>3.5)" if gap > 3.5 else ""))

        # fallback
        if not roles:
            roles["generic_oled_material"] = 0.30
            scenes.append("有机光电功能材料(需实验验证)")

        # 去重场景
        scenes = list(dict.fromkeys(scenes))

        # ── 确定主角色 ──
        primary_role = max(roles, key=roles.get) if roles else "unknown"
        primary_score = roles.get(primary_role, 0)

        # ── 置信度 ──
        confidence = self._calc_confidence(comp, primary_score)

        case.role_prediction = {
            "mechanism": mechanism,
            "color": color,
            "emission_band": emission_band,
            "wavelength_nm": wl,
            "role_scores": roles,
            "primary_role": primary_role,
            "primary_score": round(primary_score, 2),
            "reasons": reasons,
            "application_scenes": scenes,
            "confidence": confidence,
        }

        case.log(self.name,
                 f"主角色={primary_role}({primary_score:.0%}), "
                 f"机制={mechanism}, 颜色={color}, "
                 f"场景{len(scenes)}个")
        return case

    def _calc_confidence(self, comp, primary_score):
        """计算整体置信度"""
        base = int(primary_score * 70)  # 角色概率贡献

        # 数据完整性加分
        data_keys = ["S1", "T1", "f", "HOMO", "LUMO", "Lambda_hole_eV", "Lambda_electron_eV"]
        available = sum(1 for k in data_keys if comp.get(k) is not None)
        data_bonus = int(available / len(data_keys) * 30)

        return min(base + data_bonus, 99)
