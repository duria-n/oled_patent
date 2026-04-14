"""
a1_molecule_parser.py — Agent 1: 分子解析与特征构建 (v1.1)
==========================================================
修复: mol对象复用 / YAML懒加载+regex验证 / 杂原子RDKit精确统计 /
      heuristic追加poly-N-het / F修饰自动检测
"""

import re
import yaml
from pathlib import Path
from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase
from pipeline.semantic_summary import build_group_summary, build_formula_summary

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
_LIB_CACHE = None

def _get_lib():
    global _LIB_CACHE
    if _LIB_CACHE is None:
        p = _CONFIG_DIR / "group_library.yaml"
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    _LIB_CACHE = yaml.safe_load(f) or {}
                for section, items in _LIB_CACHE.items():
                    if not isinstance(items, list): continue
                    for item in items:
                        rx = item.get("regex", "")
                        if rx:
                            try: re.compile(rx)
                            except re.error: item["regex"] = ""
            except Exception:
                _LIB_CACHE = {}
        else:
            _LIB_CACHE = {}
    return _LIB_CACHE


class MoleculeParser(BaseAgent):
    name = "Agent1_MoleculeParser"

    def process(self, case: PatentCase) -> PatentCase:
        smiles = case.get_smiles()
        if not smiles:
            case.log(self.name, "SMILES为空")
            case.parsed = {"error": "empty_smiles"}
            return case

        mol = None
        if HAS_RDKIT:
            try: mol = Chem.MolFromSmiles(smiles)
            except Exception: pass

        r = {}
        r["mol_descriptors"] = self._descriptors(smiles, mol)
        r["heteroatom_stats"] = self._heteroatoms(smiles, mol)
        r["metal_center"] = self._metals(smiles, mol)
        r["perovskite"] = self._perovskite(smiles)
        r["scaffolds"] = self._match(smiles, mol, "scaffolds")
        r["donor_subs"] = self._match(smiles, mol, "donor_substituents")
        r["acceptor_subs"] = self._match(smiles, mol, "acceptor_substituents")
        r["modifiers"] = self._match(smiles, mol, "modifiers")
        self._heuristics(smiles, r)
        r["computed_summary"] = self._computed(case)
        r["system_type"] = self._system(r)
        # P2 中间层: 可执行基团总结 + 通式总结
        r["group_summary"] = build_group_summary(r)
        r["formula_summary"] = build_formula_summary(r)

        case.parsed = r
        case.log(self.name,
                 f"骨架{len(r['scaffolds'])}个, "
                 f"取代基{len(r['donor_subs'])+len(r['acceptor_subs'])}个, "
                 f"体系={r['system_type']}")
        return case

    def _descriptors(self, smiles, mol):
        d = {"mol_weight":None,"num_rings":None,"num_aromatic_rings":None,
             "heavy_atom_count":None,"rotatable_bonds":None,"tpsa":None,"logp":None}
        if mol is None:
            d["heavy_atom_count"] = len(re.findall(r'[A-Z]', smiles))
            return d
        try:
            d["mol_weight"] = round(Descriptors.MolWt(mol), 1)
            d["num_rings"] = rdMolDescriptors.CalcNumRings(mol)
            d["num_aromatic_rings"] = rdMolDescriptors.CalcNumAromaticRings(mol)
            d["heavy_atom_count"] = mol.GetNumHeavyAtoms()
            d["rotatable_bonds"] = Descriptors.NumRotatableBonds(mol)
            d["tpsa"] = round(Descriptors.TPSA(mol), 1)
            d["logp"] = round(Descriptors.MolLogP(mol), 2)
        except Exception: pass
        return d

    def _heteroatoms(self, smiles, mol):
        if mol is not None:
            s = {"aromatic_N":0,"amine_N":0,"aromatic_S":0,"aromatic_O":0,
                 "F_count":0,"Cl_count":0,"Br_count":0}
            for a in mol.GetAtoms():
                sym, ar = a.GetSymbol(), a.GetIsAromatic()
                if sym=="N": s["aromatic_N" if ar else "amine_N"] += 1
                elif sym=="S" and ar: s["aromatic_S"] += 1
                elif sym=="O" and ar: s["aromatic_O"] += 1
                elif sym=="F": s["F_count"] += 1
                elif sym=="Cl": s["Cl_count"] += 1
                elif sym=="Br": s["Br_count"] += 1
            return s
        # regex fallback
        return {
            "aromatic_N": smiles.count('n'),
            "amine_N": len(re.findall(r'(?<![a-z])N', smiles)),
            "aromatic_S": smiles.count('s'),
            "aromatic_O": smiles.count('o'),
            "F_count": len(re.findall(r'(?<![a-z])F(?![a-z])', smiles)),
            "Cl_count": len(re.findall(r'Cl', smiles)),
            "Br_count": len(re.findall(r'Br', smiles)),
        }

    def _metals(self, smiles, mol):
        found = []
        for m in _get_lib().get("metal_centers", []):
            hit = False
            if mol and m.get("smarts"):
                try:
                    p = Chem.MolFromSmarts(m["smarts"])
                    if p and mol.HasSubstructMatch(p): hit = True
                except Exception: pass
            if not hit and m.get("regex"):
                if re.search(m["regex"], smiles): hit = True
            if hit:
                found.append({"name":m["name"],"abbr":m["abbr"],"desc":m.get("desc","")})
        return found or None

    def _perovskite(self, smiles):
        metals, cations = [], []
        for c in _get_lib().get("perovskite_components", []):
            if c.get("regex") and re.search(c["regex"], smiles, re.IGNORECASE):
                (metals if c["role"]=="perovskite_metal" else cations).append(c["abbr"])
        if metals:
            halides = [h for h, p in [("Cl","Cl"),("Br","Br"),("I",r'(?<![a-z])I(?![a-z])')] if re.search(p, smiles)]
            return {"metals":metals,"cations":cations,"halides":halides,"is_perovskite":True}
        return {"is_perovskite":False}

    def _match(self, smiles, mol, category):
        found, seen = [], set()
        for g in _get_lib().get(category, []):
            if g["abbr"] in seen: continue
            hit, cnt = False, 0
            if mol and g.get("smarts"):
                try:
                    p = Chem.MolFromSmarts(g["smarts"])
                    if p:
                        ms = mol.GetSubstructMatches(p)
                        if ms: hit, cnt = True, len(ms)
                except Exception: pass
            if not hit and g.get("regex"):
                try:
                    ms = re.findall(g["regex"], smiles, re.IGNORECASE)
                    if ms: hit, cnt = True, len(ms)
                except re.error: pass
            if hit:
                seen.add(g["abbr"])
                found.append({"name":g["name"],"abbr":g["abbr"],"role":g.get("role",""),
                              "strength":g.get("strength",""),"desc":g.get("desc",""),
                              "count":cnt,"method":"smarts" if mol else "regex"})
        return found

    def _heuristics(self, smiles, r):
        het = r["heteroatom_stats"]
        abbrs = {s["abbr"] for s in r["scaffolds"]}

        # poly-N-het (always append if >=4 aromatic N, even if other scaffolds exist)
        if het["aromatic_N"] >= 4 and "poly-N-het" not in abbrs:
            r["scaffolds"].append({"name":"多氮杂芳环体系","abbr":"poly-N-het","role":"scaffold",
                "strength":"—","desc":f"含{het['aromatic_N']}个芳香N","count":1,"method":"heuristic"})

        # S-het fallback
        if het["aromatic_S"]>=1 and het["aromatic_N"]>=2 and not abbrs&{"BT","Tz","PTZ","BThd"}:
            if re.search(r'sc|cs', smiles):
                r["scaffolds"].append({"name":"含硫杂环(苯并噻唑类)","abbr":"S-het","role":"scaffold",
                    "strength":"—","desc":"含S-N杂环","count":1,"method":"heuristic"})

        # O-het fallback
        if het["aromatic_O"]>=1 and het["aromatic_N"]>=2 and not abbrs&{"BO","Oz","PXZ","DBF"}:
            if re.search(r'oc|co', smiles):
                r["scaffolds"].append({"name":"含氧杂环(苯并噁唑类)","abbr":"O-het","role":"scaffold",
                    "strength":"—","desc":"含O-N杂环","count":1,"method":"heuristic"})

        # CN
        cn = len(re.findall(r"C#N", smiles))
        if cn>0 and not any(a["abbr"]=="CN" for a in r["acceptor_subs"]):
            r["acceptor_subs"].append({"name":f"氰基 ×{cn}","abbr":"CN","role":"acceptor_sub",
                "strength":"强","desc":"氰基","count":cn,"method":"heuristic"})

        # F
        fc = het.get("F_count", 0)
        if fc>0 and not any(m["abbr"]=="F" for m in r["modifiers"]):
            r["modifiers"].append({"name":f"氟代 ×{fc}","abbr":"F","role":"modifier",
                "strength":"弱","desc":"氟取代","count":fc,"method":"heuristic"})

    def _computed(self, case):
        c = case.input.get("computed", {})
        s = {}
        HOMO,LUMO = c.get("HOMO"), c.get("LUMO")
        S1,T1 = c.get("S1"), c.get("T1")
        lh,le = c.get("Lambda_hole_eV"), c.get("Lambda_electron_eV")
        if HOMO is not None and LUMO is not None: s["homo_lumo_gap"] = round(abs(LUMO-HOMO), 4)
        if S1 is not None and T1 is not None: s["delta_est"] = round(abs(S1-T1), 4)
        if S1 is not None and S1>0: s["emission_wavelength_nm"] = round(1240.0/S1, 1)
        if lh is not None and le is not None and le>0: s["lambda_ratio"] = round(lh/le, 3)
        for k in ["HOMO","LUMO","S1","T1","f","Dipole","n_atoms",
                   "Lambda_hole_eV","Lambda_electron_eV","Alpha_iso_au","Volume_Angstrom3","AIP_eV","AEA_eV"]:
            if c.get(k) is not None: s[k] = c[k]
        return s

    def _system(self, r):
        if r.get("perovskite",{}).get("is_perovskite"): return "perovskite"
        metal = r.get("metal_center")
        if metal:
            ab = [m["abbr"] for m in metal]
            if "Ir" in ab: return "ir_complex"
            if "Pt" in ab: return "pt_complex"
            if "Cu" in ab: return "cu_complex"
            return "metal_complex"
        return "organic"
