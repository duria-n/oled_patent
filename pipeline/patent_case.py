"""
patent_case.py — 统一数据对象
================================
所有Agent共享的PatentCase对象，每个Agent读取前级字段、写入自己的字段。
支持JSON序列化/反序列化，方便调试和缓存。
"""

import json
import uuid
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


class PatentCase:
    """
    统一数据管道对象。
    
    结构:
        input     — 原始输入 (SMILES + 计算数据 + 实验数据)
        parsed    — Agent1输出: 结构解析结果
        innovations — Agent2输出: 创新点候选
        novelty_check — Agent3输出: 新颖性预筛
        evidence_chain — Agent4输出: 证据链
        role_prediction — Agent5输出: 角色/场景判断
        draft     — Agent6输出: 专利文书草案
        review    — Agent7输出: 审查报告
        meta      — 元信息 (时间戳, 版本, 处理日志)
    """

    def __init__(self, smiles: str = "", computed: dict = None, experimental: dict = None,
                 name: str = "", patent_id: str = ""):
        # ── 输入层 ──
        self.input = {
            "molecule_id": name or f"M-{uuid.uuid4().hex[:8]}",
            "smiles": smiles,
            "name": name,
            "patent_id": patent_id,
            "computed": computed or {},
            "experimental": experimental or {},
        }

        # ── 中间层 (各Agent依次填充) ──
        self.parsed = {}          # Agent 1
        self.innovations = []     # Agent 2
        self.novelty_check = {}   # Agent 3
        self.evidence_chain = {}  # Agent 4
        self.role_prediction = {} # Agent 5

        # ── 输出层 ──
        self.draft = {}           # Agent 6
        self.review = {}          # Agent 7

        # ── 元信息 ──
        self.meta = {
            "created_at": datetime.now().isoformat(),
            "version": "1.0",
            "pipeline_log": [],
        }

    def log(self, agent_name: str, message: str):
        """记录Agent处理日志"""
        self.meta["pipeline_log"].append({
            "agent": agent_name,
            "time": datetime.now().isoformat(),
            "message": message,
        })

    def get_smiles(self) -> str:
        return self.input.get("smiles", "")

    def get_computed(self, key: str, default=None):
        return self.input.get("computed", {}).get(key, default)

    def get_experimental(self, key: str, default=None):
        return self.input.get("experimental", {}).get(key, default)

    # ── 序列化 ──
    def to_dict(self) -> dict:
        return {
            "input": self.input,
            "parsed": self.parsed,
            "innovations": self.innovations,
            "novelty_check": self.novelty_check,
            "evidence_chain": self.evidence_chain,
            "role_prediction": self.role_prediction,
            "draft": self.draft,
            "review": self.review,
            "meta": self.meta,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)

    def save(self, path: str):
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "PatentCase":
        pc = cls()
        pc.input = d.get("input", {})
        pc.parsed = d.get("parsed", {})
        pc.innovations = d.get("innovations", [])
        pc.novelty_check = d.get("novelty_check", {})
        pc.evidence_chain = d.get("evidence_chain", {})
        pc.role_prediction = d.get("role_prediction", {})
        pc.draft = d.get("draft", {})
        pc.review = d.get("review", {})
        pc.meta = d.get("meta", {})
        return pc

    @classmethod
    def from_json(cls, json_str: str) -> "PatentCase":
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def load(cls, path: str) -> "PatentCase":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_csv_row(cls, row: dict) -> "PatentCase":
        """从CSV行创建PatentCase，自动分离SMILES和计算数据"""
        smiles = row.get("SMILES", "")
        name = row.get("Name", "")
        patent_id = row.get("patent_id", "")

        # 非计算字段
        skip_keys = {"SMILES", "Name", "patent_id"}
        # 实验字段
        exp_keys = {"PLQY", "EQE", "EL_peak", "CIE_x", "CIE_y", "Td", "Tg", "lifetime_ns"}

        computed = {}
        experimental = {}
        for k, v in row.items():
            if k in skip_keys or v is None:
                continue
            try:
                val = float(v)
            except (ValueError, TypeError):
                continue
            if k in exp_keys:
                experimental[k] = val
            else:
                computed[k] = val

        return cls(smiles=smiles, computed=computed, experimental=experimental,
                   name=name, patent_id=patent_id)

    def __repr__(self):
        sid = self.input.get("molecule_id", "?")
        sm = self.get_smiles()[:40]
        stages = []
        if self.parsed: stages.append("parsed")
        if self.role_prediction: stages.append("role")
        if self.innovations: stages.append("innov")
        if self.draft: stages.append("draft")
        if self.review: stages.append("review")
        return f"<PatentCase {sid} smiles='{sm}...' stages=[{','.join(stages)}]>"
