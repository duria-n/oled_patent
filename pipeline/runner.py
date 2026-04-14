"""
runner.py — 管道执行器
========================
串行执行 Agent 链，支持单分子和批量CSV处理。
"""

import sys
import json
import uuid
import pandas as pd
from pathlib import Path
from io import StringIO
from datetime import datetime, timezone

# 确保项目根目录在path中
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline.patent_case import PatentCase
from agents.a0_input_guard import InputGuardAgent, canonical_smiles_key
from agents.a1_molecule_parser import MoleculeParser
from agents.a2_innovation_miner import InnovationMiner
from agents.a3_novelty_screener import NoveltyScreener
from agents.a4_evidence_builder import EvidenceBuilder
from agents.a5_role_classifier import RoleClassifier
from agents.a6_patent_writer import PatentWriter
from agents.a7_patent_reviewer import PatentReviewer


# ── Agent注册表 ──
AGENT_REGISTRY = {
    "a0": InputGuardAgent,
    "a1": MoleculeParser,
    "a2": InnovationMiner,
    "a3": NoveltyScreener,
    "a4": EvidenceBuilder,
    "a5": RoleClassifier,
    "a6": PatentWriter,
    "a7": PatentReviewer,
}


class PipelineRunner:
    """串行执行Agent链"""

    def __init__(self, agent_ids=None):
        """
        agent_ids: 要执行的Agent ID列表，默认全部。
                   例如 ["a1", "a5"] 只跑解析和角色判断。
        """
        if agent_ids is None:
            agent_ids = sorted(AGENT_REGISTRY.keys())

        self.agents = []
        for aid in agent_ids:
            cls = AGENT_REGISTRY.get(aid)
            if cls is None:
                print(f"[WARN] Agent '{aid}' 未注册，跳过")
                continue
            self.agents.append(cls())

    def run_single(self, case: PatentCase) -> PatentCase:
        """处理单个PatentCase"""
        for agent in self.agents:
            case = agent.run(case)
        return case

    def run_smiles(self, smiles: str, computed: dict = None, name: str = "") -> PatentCase:
        """从SMILES创建并处理"""
        case = PatentCase(smiles=smiles, computed=computed or {}, name=name)
        self._ensure_case_ids(case, row_idx=None)
        return self.run_single(case)

    @staticmethod
    def _new_task_id() -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"task_{ts}_{uuid.uuid4().hex[:8]}"

    @staticmethod
    def _ensure_case_ids(case: PatentCase, row_idx=None, task_id: str = None):
        meta = case.meta if isinstance(case.meta, dict) else {}
        if task_id and not meta.get("task_id"):
            meta["task_id"] = task_id
        if not meta.get("trace_id"):
            meta["trace_id"] = f"trace_{uuid.uuid4().hex[:12]}"
        if row_idx is not None:
            meta["row_index"] = int(row_idx)
        case.meta = meta

    @staticmethod
    def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
        """清洗列名，并对常见别名做宽松映射。"""
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        lower_map = {c.lower(): c for c in df.columns}

        if "SMILES" not in df.columns:
            for alias in ["smiles", "smile", "canonical_smiles", "canonicalsmiles"]:
                col = lower_map.get(alias)
                if col:
                    df = df.rename(columns={col: "SMILES"})
                    break

        if "Name" not in df.columns:
            for alias in ["name", "molecule", "id", "compound", "compound_name"]:
                col = lower_map.get(alias)
                if col:
                    df = df.rename(columns={col: "Name"})
                    break

        return df

    def run_dataframe(self, df: pd.DataFrame) -> list:
        """批量处理DataFrame，返回PatentCase列表。"""
        df = self._normalize_dataframe_columns(df)

        if "SMILES" not in df.columns:
            raise ValueError("输入表格缺少SMILES列（支持别名：smiles/smile/canonical_smiles）")

        results = []
        task_id = self._new_task_id()
        seen = {}
        for row_idx, row in df.iterrows():
            d = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
            sm = str(d.get("SMILES", "")).strip()
            if not sm:
                continue
            d["SMILES"] = sm
            key = canonical_smiles_key(sm)
            if key in seen:
                prev = seen[key]["row"]
                prev_case = seen[key]["case"]
                # 冲突字段记录: 同一结构但计算值不一致
                conflict_fields = []
                for k, v in d.items():
                    if k in {"SMILES", "Name", "patent_id"}:
                        continue
                    pv = prev.get(k)
                    if pv is None or v is None:
                        continue
                    try:
                        if float(pv) != float(v):
                            conflict_fields.append(k)
                    except (TypeError, ValueError):
                        if str(pv) != str(v):
                            conflict_fields.append(k)

                dup_meta = prev_case.meta.setdefault("dedup", {})
                dup_meta["duplicate_count"] = int(dup_meta.get("duplicate_count", 0)) + 1
                rows = dup_meta.setdefault("duplicate_row_indices", [])
                rows.append(int(row_idx))
                if conflict_fields:
                    merged = set(dup_meta.get("conflict_fields", []))
                    merged.update(conflict_fields)
                    dup_meta["conflict_fields"] = sorted(merged)
                    prev_case.log("PipelineRunner",
                                  f"去重: 与第{int(row_idx)}行重复，冲突字段={','.join(sorted(set(conflict_fields)))}")
                else:
                    prev_case.log("PipelineRunner", f"去重: 与第{int(row_idx)}行重复（字段一致）")
                # 去重策略: 首条为主，后续重复跳过
                continue

            case = PatentCase.from_csv_row(d)
            self._ensure_case_ids(case, row_idx=row_idx, task_id=task_id)
            seen[key] = {"row": d, "case": case}
            try:
                case = self.run_single(case)
            except Exception as e:
                case.log("PipelineRunner", f"处理失败: {e}")
            results.append(case)

        return results

    def run_csv(self, csv_path_or_text: str) -> list:
        """批量处理CSV，返回PatentCase列表"""
        s = str(csv_path_or_text)

        # 先按“CSV文本”解析，避免把整段文本误当成路径触发 OSError: File name too long
        try:
            df_text = pd.read_csv(StringIO(s), sep=None, engine="python")
            if any(str(c).strip().lower() in ("smiles", "smile", "canonical_smiles", "canonicalsmiles")
                   for c in df_text.columns):
                return self.run_dataframe(df_text)
        except Exception:
            pass

        try:
            p = Path(s)
            if p.exists():
                return self.run_dataframe(pd.read_csv(p))
        except OSError:
            # 例如 errno 36: file name too long，忽略并给出统一错误
            pass

        raise ValueError("无法解析输入。请提供有效CSV文本，或可访问的CSV文件路径。")

    def run_csv_to_summary(self, csv_path: str) -> pd.DataFrame:
        """批量处理并返回汇总DataFrame"""
        return self.run_csv_to_summary_from_cases(self.run_csv(csv_path))

    def run_csv_to_summary_from_cases(self, cases: list) -> pd.DataFrame:
        """从已处理的cases生成汇总DataFrame (避免重复处理)"""
        rows = []
        for c in cases:
            rp = c.role_prediction
            comp = c.parsed.get("computed_summary", {})
            rows.append({
                "name": c.input.get("name", ""),
                "smiles": c.get_smiles()[:60],
                "system_type": c.parsed.get("system_type", ""),
                "scaffolds": "/".join(s["abbr"] for s in c.parsed.get("scaffolds", [])),
                "mechanism": rp.get("mechanism", ""),
                "color": rp.get("color", ""),
                "primary_role": rp.get("primary_role", ""),
                "role_score": rp.get("primary_score", 0),
                "confidence": rp.get("confidence", 0),
                "ΔEST": comp.get("delta_est"),
                "f": comp.get("f"),
                "T1": comp.get("T1"),
                "λ(nm)": comp.get("emission_wavelength_nm"),
                "scenes": "; ".join(rp.get("application_scenes", [])[:3]),
            })
        return pd.DataFrame(rows)


# ── CLI ──
def main():
    import argparse
    parser = argparse.ArgumentParser(description="OLED Patent Scientist Pipeline")
    sub = parser.add_subparsers(dest="cmd")

    # 单分子
    p1 = sub.add_parser("analyze", help="分析单个分子")
    p1.add_argument("smiles", help="SMILES字符串")
    p1.add_argument("--data", type=str, help="JSON格式计算数据")
    p1.add_argument("--name", default="", help="分子名称")
    p1.add_argument("--save", default="", help="保存JSON到文件")

    # 批量
    p2 = sub.add_parser("batch", help="批量处理CSV")
    p2.add_argument("csv", help="CSV文件路径")
    p2.add_argument("--output", "-o", default="", help="输出汇总CSV")
    p2.add_argument("--json-dir", default="", help="逐个保存JSON的目录")

    args = parser.parse_args()

    runner = PipelineRunner(["a0", "a1", "a5", "a2", "a3", "a4", "a6", "a7"])

    if args.cmd == "analyze":
        computed = json.loads(args.data) if args.data else {}
        case = runner.run_smiles(args.smiles, computed, args.name)

        # 输出
        rp = case.role_prediction
        print(f"\n{'='*60}")
        print(f"  {case.input.get('name', 'Unknown')}")
        print(f"{'='*60}")
        print(f"  体系: {case.parsed.get('system_type')}")
        print(f"  骨架: {', '.join(s['name'] for s in case.parsed.get('scaffolds', []))}")
        print(f"  机制: {rp.get('mechanism')}")
        print(f"  颜色: {rp.get('color')} ({rp.get('wavelength_nm', '?')} nm)")
        print(f"  主角色: {rp.get('primary_role')} ({rp.get('primary_score', 0):.0%})")
        print(f"  置信度: {rp.get('confidence', 0)}%")
        print(f"\n  角色分数:")
        for role, score in sorted(rp.get("role_scores", {}).items(), key=lambda x: -x[1]):
            bar = "█" * int(score * 20)
            print(f"    {role:25s} {score:.0%} {bar}")
        print(f"\n  判断理由:")
        for r in rp.get("reasons", []):
            print(f"    • {r}")
        print(f"\n  应用场景:")
        for s in rp.get("application_scenes", []):
            print(f"    → {s}")

        if args.save:
            case.save(args.save)
            print(f"\n  已保存: {args.save}")

        # 管道日志
        print(f"\n  管道日志:")
        for log in case.meta.get("pipeline_log", []):
            print(f"    [{log['agent']}] {log['message']}")

    elif args.cmd == "batch":
        print(f"处理 {args.csv} ...")
        cases = runner.run_csv(args.csv)
        df = runner.run_csv_to_summary_from_cases(cases)
        print(f"\n{df.to_string(index=False)}")

        if args.output:
            df.to_csv(args.output, index=False)
            print(f"\n汇总已保存: {args.output}")

        if args.json_dir:
            Path(args.json_dir).mkdir(exist_ok=True)
            for c in cases:
                name = c.input.get("name", c.input.get("molecule_id", "unknown"))
                safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
                c.save(f"{args.json_dir}/{safe}.json")
            print(f"JSON已保存到: {args.json_dir}/")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
