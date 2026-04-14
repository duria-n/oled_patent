"""
base_agent.py — Agent基类
==========================
所有Agent继承此类，实现统一的 process(patent_case) -> patent_case 接口。
"""

from abc import ABC, abstractmethod
import time
from pipeline.patent_case import PatentCase


class BaseAgent(ABC):
    """
    Agent基类。

    子类必须实现:
        name: str             — Agent名称
        process(case) -> case — 核心处理逻辑

    基类自动处理:
        - 日志记录
        - 耗时统计
        - 异常捕获
    """

    name: str = "BaseAgent"

    def run(self, case: PatentCase) -> PatentCase:
        """统一入口: 包装process()，添加日志和计时"""
        case.log(self.name, f"开始处理")
        t0 = time.time()
        try:
            case = self.process(case)
            elapsed = time.time() - t0
            case.log(self.name, f"完成 ({elapsed:.2f}s)")
        except Exception as e:
            elapsed = time.time() - t0
            case.log(self.name, f"错误: {str(e)} ({elapsed:.2f}s)")
            raise
        return case

    @abstractmethod
    def process(self, case: PatentCase) -> PatentCase:
        """子类实现: 读取case中前级字段，写入自己的字段，返回case"""
        raise NotImplementedError
