"""
a3_novelty_screener.py — Agent 3: 新颖性预筛
=============================================
对标 AI-Scientist-v2 的 novelty assessment via Semantic Scholar。
本地版: 基于公知材料库+骨架指纹进行相似性比对。
不做法律结论，只做预筛风险提示。

后续可接入:
  - 专利全文检索API (如CNKI/Espacenet)
  - Semantic Scholar论文检索
  - 化学结构数据库 (SciFinder/Reaxys)
"""

import re
from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

# ── 公知材料库 (从YAML加载) ──
_KNOWN_CACHE = None

def _load_known_materials():
    global _KNOWN_CACHE
    if _KNOWN_CACHE is not None:
        return _KNOWN_CACHE
    import yaml
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "data" / "known_materials.yaml"
    materials = []
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        for role, items in data.items():
            if isinstance(items, list):
                for item in items:
                    materials.append({**item, "role": role})
    if not materials:
        # 最小fallback
        materials = [
            {"name": "CBP", "smiles": "c1ccc(-c2ccc(-n3c4ccccc4c4ccccc43)cc2)cc1", "role": "host", "note": "经典主体"},
            {"name": "NPB", "smiles": "c1ccc(-c2ccc(N(c3ccccc3)c3ccc4ccccc4c3)cc2)cc1", "role": "htm", "note": "经典HTL"},
        ]
    _KNOWN_CACHE = materials
    return _KNOWN_CACHE


class NoveltyScreener(BaseAgent):
    name = "Agent3_NoveltyScreener"

    def process(self, case: PatentCase) -> PatentCase:
        smiles = case.get_smiles()
        parsed = case.parsed
        role_pred = case.role_prediction
        scaffolds = parsed.get("scaffolds", [])
        primary_role = role_pred.get("primary_role", "")

        nearest_hits = []
        differentiation = []
        risk_flags = []

        # ── 1. 结构指纹相似性 (RDKit Morgan fingerprint) ──
        fp_results = self._fingerprint_search(smiles)
        for hit in fp_results:
            nearest_hits.append(hit)
            if hit["similarity"] > 0.7:
                risk_flags.append(f"与公知材料{hit['name']}结构高度相似(Tanimoto={hit['similarity']:.2f})")

        # ── 2. 骨架组合比对 ──
        scaff_set = frozenset(s["abbr"] for s in scaffolds)
        scaff_novelty = self._assess_scaffold_novelty(scaff_set)
        if scaff_novelty["is_common"]:
            risk_flags.append(f"骨架组合({'/'.join(scaff_set)})在OLED领域较常见")
        else:
            differentiation.append(f"骨架组合({'/'.join(scaff_set)})较少见于已知OLED材料")

        # ── 3. 角色-骨架交叉检查 ──
        role_scaff_risk = self._role_scaffold_check(primary_role, scaff_set)
        if role_scaff_risk:
            risk_flags.append(role_scaff_risk)

        # ── 4. 常规取代判断 ──
        is_routine = self._check_routine_substitution(parsed)
        if is_routine:
            risk_flags.append("取代模式可能被视为常规取代(常见D-A组合)")

        # ── 5. 意外技术效果线索 ──
        unexpected = self._find_unexpected_effects(case)
        for ue in unexpected:
            differentiation.append(ue)

        # ── 6. 综合评分 ──
        novelty_score = 5
        inventiveness_score = 5
        supportability_score = 5

        # novelty扣分
        if any(h["similarity"] > 0.8 for h in fp_results):
            novelty_score = 1
        elif any(h["similarity"] > 0.6 for h in fp_results):
            novelty_score = 3
        elif not fp_results:
            novelty_score = 4  # 无相似结构 → 可能新颖

        # inventiveness扣分
        if is_routine:
            inventiveness_score -= 2
        if scaff_novelty["is_common"]:
            inventiveness_score -= 1
        if not differentiation:
            inventiveness_score -= 1
        inventiveness_score = max(1, inventiveness_score)

        # supportability基于证据链
        evidence = case.evidence_chain
        if evidence:
            gaps = len(evidence.get("data_gaps", []))
            high_effects = sum(1 for e in evidence.get("technical_effect", []) if e.get("confidence") == "high")
            if gaps > 3: supportability_score -= 2
            if high_effects == 0: supportability_score -= 1
            supportability_score = max(1, supportability_score)

        total = novelty_score + inventiveness_score + supportability_score
        if total >= 12:
            risk_level = "low"
        elif total >= 8:
            risk_level = "medium"
        else:
            risk_level = "high"

        case.novelty_check = {
            "nearest_prior_art": nearest_hits[:5],
            "differentiation_points": differentiation,
            "risk_flags": risk_flags,
            "is_routine_substitution": is_routine,
            "patentability_score": {
                "novelty": novelty_score,
                "inventiveness": inventiveness_score,
                "supportability": supportability_score,
                "total": total,
                "risk_level": risk_level,
            },
            "recommendation": self._gen_recommendation(risk_level, risk_flags, differentiation),
        }

        case.log(self.name,
                 f"新颖性预筛: {risk_level}风险, "
                 f"N={novelty_score}/I={inventiveness_score}/S={supportability_score}, "
                 f"相似材料{len(nearest_hits)}个, 差异点{len(differentiation)}个")
        return case

    def _fingerprint_search(self, smiles):
        if not HAS_RDKIT or not smiles:
            return []
        try:
            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                return []
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        except Exception:
            return []

        results = []
        for km in _load_known_materials():
            if not km["smiles"]:
                continue
            try:
                km_mol = Chem.MolFromSmiles(km["smiles"])
                if not km_mol:
                    continue
                km_fp = AllChem.GetMorganFingerprintAsBitVect(km_mol, 2, nBits=2048)
                sim = DataStructs.TanimotoSimilarity(fp, km_fp)
                if sim > 0.2:
                    results.append({
                        "name": km["name"],
                        "role": km["role"],
                        "note": km["note"],
                        "similarity": round(sim, 3),
                    })
            except Exception:
                continue

        results.sort(key=lambda x: -x["similarity"])
        return results[:5]

    def _assess_scaffold_novelty(self, scaff_set):
        common_combos = [
            {"Cz"}, {"Cz", "TRZ"}, {"Cz", "CN"}, {"Cz", "Py"},
            {"Fl"}, {"Fl", "Py"}, {"Ant"}, {"Nap"},
            {"Ph"}, {"BiPh"}, {"Cz", "Pm"},
        ]
        is_common = any(scaff_set == cs or (scaff_set and scaff_set <= cs) for cs in common_combos)
        return {"is_common": is_common, "known_combos_checked": len(common_combos)}

    def _role_scaffold_check(self, role, scaff_set):
        # 检查：这个角色+骨架的组合是否已经被充分研究
        saturated = {
            "host": [{"Cz"}, {"Cz", "Py"}, {"Cz", "TRZ"}],
            "htm": [{"Cz"}, {"TPA"}],
            "emitter_tadf": [{"Cz", "TRZ"}, {"Cz", "CN"}, {"Ac", "TRZ"}],
        }
        known = saturated.get(role, [])
        for ks in known:
            if scaff_set and scaff_set <= ks:
                return f"{role}+{'/'.join(scaff_set)}组合已被充分研究，需强调差异化"
        return None

    def _check_routine_substitution(self, parsed):
        donors = parsed.get("donor_subs", [])
        acceptors = parsed.get("acceptor_subs", [])
        # 常见D-A对
        common_pairs = [
            ({"TPA", "DPA", "NMe2"}, {"CN", "TRZ", "Pm"}),
        ]
        d_set = {d["abbr"] for d in donors}
        a_set = {a["abbr"] for a in acceptors}
        for cd, ca in common_pairs:
            if d_set & cd and a_set & ca:
                return True
        return False

    def _find_unexpected_effects(self, case):
        effects = []
        comp = case.parsed.get("computed_summary", {})
        role_pred = case.role_prediction
        roles = role_pred.get("role_scores", {})

        # 多角色 = 潜在意外效果
        multi = [r for r, s in roles.items() if s > 0.5]
        if len(multi) >= 3:
            effects.append(f"一材多角色({'/'.join(multi)})的多功能特性可作为意外技术效果论证")

        # UV发光 + 高T1 + 好传输 = 三重优势
        T1 = comp.get("T1")
        lh = comp.get("Lambda_hole_eV")
        wl = comp.get("emission_wavelength_nm")
        if wl and wl < 400 and T1 and T1 > 2.5 and lh and lh < 0.2:
            effects.append("紫外发射+高T1+低重组能的三重优势组合较为罕见")

        # 大分子量但低重组能
        mw = case.parsed.get("mol_descriptors", {}).get("mol_weight")
        if mw and mw > 500 and lh and lh < 0.2:
            effects.append(f"大分子(MW={mw})但保持低重组能(λ_h={lh:.3f})，可能是结构设计创新")

        return effects

    def _gen_recommendation(self, risk, flags, diffs):
        if risk == "low":
            return "新颖性风险较低，建议直接进入专利撰写流程"
        elif risk == "medium":
            recs = ["建议在说明书中重点论述以下差异化要素:"]
            for d in diffs[:3]:
                recs.append(f"  · {d}")
            if flags:
                recs.append("需要应对的风险:")
                for f in flags[:3]:
                    recs.append(f"  ⚠ {f}")
            return "\n".join(recs)
        else:
            return "新颖性/创造性风险较高，建议: (1)补充实验数据证明意外技术效果; (2)缩窄权利要求范围; (3)考虑增加对比例"
