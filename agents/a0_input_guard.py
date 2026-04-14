"""
a0_input_guard.py — Agent 0: 输入归一化与质量门控
====================================================
在进入结构解析前完成:
  - SMILES标准化/主片段提取(去盐去溶剂)
  - 输入路由标记(organic/metal_complex/perovskite/mixed)
  - 计算字段单位归一化 + 异常范围检查
  - 缺失关键字段标记
  - trace_id/task_id补全
"""

import re
import uuid
from datetime import datetime, timezone

from agents.base_agent import BaseAgent
from pipeline.patent_case import PatentCase

try:
    from rdkit import Chem
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


_METAL_RE = re.compile(r"(?<![a-z])(Ir|Pt|Os|Ru|Re|Au|Cu)(?![a-z])")
_PEROV_RE = re.compile(r"(?<![a-z])(Pb|Sn)(?![a-z])", re.IGNORECASE)
_KEY_FIELDS = ["HOMO", "LUMO", "S1", "T1", "f", "Lambda_hole_eV", "Lambda_electron_eV"]

_EXPECTED_RANGE = {
    "HOMO": (-12.0, -1.0),
    "LUMO": (-8.0, 1.0),
    "S1": (0.5, 8.0),
    "T1": (0.3, 8.0),
    "f": (0.0, 3.0),
    "Lambda_hole_eV": (0.0, 5.0),
    "Lambda_electron_eV": (0.0, 5.0),
    "Dipole": (0.0, 40.0),
    "AIP_eV": (0.0, 20.0),
    "AEA_eV": (-5.0, 20.0),
}


def _as_float(v):
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _smiles_fragment_score(smiles: str):
    if not smiles:
        return (0, 0)
    if HAS_RDKIT:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                has_c = any(a.GetSymbol() == "C" for a in mol.GetAtoms())
                return (1 if has_c else 0, mol.GetNumHeavyAtoms())
        except Exception:
            pass
    has_c_fallback = "C" in smiles or "c" in smiles
    # fallback兼容芳香小写原子(c/n/o/s/p/b)
    heavy_fallback = len(re.findall(r"[A-Z][a-z]?|[cnospb]", smiles))
    return (1 if has_c_fallback else 0, heavy_fallback)


def normalize_smiles_record(smiles: str) -> dict:
    """
    归一化SMILES并返回用于溯源的结构信息。
    无法解析时返回 raw_smiles 并附带 invalid 标记。
    """
    raw = (smiles or "").strip()
    if not raw:
        return {
            "raw_smiles": "",
            "canonical_smiles": "",
            "main_fragment_smiles": "",
            "fragment_count": 0,
            "removed_fragments": [],
            "invalid": True,
            "errors": ["SMILES为空"],
        }

    errors = []
    canonical = raw
    fragments = [raw]

    if HAS_RDKIT:
        try:
            mol = Chem.MolFromSmiles(raw)
            if mol is None:
                return {
                    "raw_smiles": raw,
                    "canonical_smiles": raw,
                    "main_fragment_smiles": raw,
                    "fragment_count": 1,
                    "removed_fragments": [],
                    "invalid": True,
                    "errors": ["SMILES无法解析"],
                }
            canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            fragments = [f for f in canonical.split(".") if f]
        except Exception:
            errors.append("RDKit标准化失败，降级为原始SMILES")
            fragments = [f for f in raw.split(".") if f] or [raw]
            canonical = ".".join(fragments)
    else:
        fragments = [f for f in raw.split(".") if f] or [raw]
        canonical = ".".join(fragments)

    frag_infos = []
    for frag in fragments:
        has_c, heavy = _smiles_fragment_score(frag)
        frag_infos.append((frag, has_c, heavy))

    frag_infos.sort(key=lambda x: (x[1], x[2], len(x[0])), reverse=True)
    main = frag_infos[0][0] if frag_infos else canonical
    removed = [x[0] for x in frag_infos[1:]] if len(frag_infos) > 1 else []

    return {
        "raw_smiles": raw,
        "canonical_smiles": canonical,
        "main_fragment_smiles": main,
        "fragment_count": len(fragments),
        "removed_fragments": removed,
        "invalid": False,
        "errors": errors,
    }


def canonical_smiles_key(smiles: str) -> str:
    rec = normalize_smiles_record(smiles)
    return rec.get("main_fragment_smiles") or rec.get("canonical_smiles") or (smiles or "").strip()


class InputGuardAgent(BaseAgent):
    name = "Agent0_InputGuard"

    def process(self, case: PatentCase) -> PatentCase:
        self._ensure_ids(case)

        rec = normalize_smiles_record(case.get_smiles())
        if rec["invalid"]:
            raise ValueError(f"输入质量门控失败: {', '.join(rec.get('errors', []) or ['invalid_smiles'])}")

        # 输入归一化: 统一以 main_fragment_smiles 进入后续链路
        case.input["raw_smiles"] = rec["raw_smiles"]
        case.input["canonical_smiles"] = rec["canonical_smiles"]
        case.input["smiles"] = rec["main_fragment_smiles"]

        computed = case.input.get("computed", {}) or {}
        norm_computed, qa = self._normalize_computed(computed)
        case.input["computed"] = norm_computed

        route = self._route_input(rec["canonical_smiles"], rec["fragment_count"])
        missing = [k for k in _KEY_FIELDS if norm_computed.get(k) is None]

        case.meta["input_guard"] = {
            "route": route,
            "fragment_count": rec["fragment_count"],
            "removed_fragments": rec["removed_fragments"],
            "unit_conversions": qa["unit_conversions"],
            "range_warnings": qa["range_warnings"],
            "missing_key_fields": missing,
            "status": "warn" if (qa["range_warnings"] or missing or rec["removed_fragments"]) else "ok",
        }

        case.log(
            self.name,
            f"route={route}, main_smiles={case.get_smiles()}, 缺失关键字段{len(missing)}个, "
            f"单位转换{len(qa['unit_conversions'])}项",
        )
        return case

    def _ensure_ids(self, case: PatentCase):
        if not case.meta.get("trace_id"):
            case.meta["trace_id"] = f"trace_{uuid.uuid4().hex[:12]}"
        if not case.meta.get("task_id"):
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            case.meta["task_id"] = f"task_{ts}_{uuid.uuid4().hex[:8]}"

    def _route_input(self, canonical_smiles: str, fragment_count: int) -> str:
        if _PEROV_RE.search(canonical_smiles):
            return "perovskite_or_inorganic"
        if _METAL_RE.search(canonical_smiles):
            return "metal_complex"
        if fragment_count > 1:
            return "mixed_or_salt"
        return "organic"

    def _normalize_computed(self, computed: dict):
        out = {}
        unit_conversions = []
        range_warnings = []

        for k, v in (computed or {}).items():
            f = _as_float(v)
            if f is None:
                out[k] = v
                continue

            new_v = f
            converted = False

            # 常见单位修正: meV -> eV
            if k in {"S1", "T1", "HOMO", "LUMO", "Lambda_hole_eV", "Lambda_electron_eV", "AIP_eV", "AEA_eV"}:
                if abs(f) > 20 and abs(f) <= 20000:
                    new_v = f / 1000.0
                    converted = True

            # 常见单位修正: Angstrom -> nm
            if k in {"emission_wavelength_nm", "EL_peak"}:
                if f > 2000 and f <= 20000:
                    new_v = f / 10.0
                    converted = True

            # sign修正(仅HOMO/LUMO，极常见录入错误)
            if k in {"HOMO", "LUMO"} and new_v > 0:
                new_v = -new_v
                converted = True

            out[k] = float(new_v)
            if converted:
                unit_conversions.append({"field": k, "from": f, "to": float(new_v)})

            r = _EXPECTED_RANGE.get(k)
            if r is not None and not (r[0] <= out[k] <= r[1]):
                range_warnings.append({"field": k, "value": out[k], "expected": list(r)})

        return out, {"unit_conversions": unit_conversions, "range_warnings": range_warnings}
