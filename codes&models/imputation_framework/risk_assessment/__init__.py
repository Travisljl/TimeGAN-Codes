"""
风险评估模块

提供重金属风险评价和数据集构造功能，用于评估不同插补方法对下游风险预测的影响。

核心组件：
- RiskCalculator: 计算风险指标（内梅罗指数、生态风险指数等）
- RiskDatasetBuilder: 构造风险预测数据集
- RiskDataLoader: 数据加载器

"""

from .risk_calculator import RiskCalculator
from .dataset_builder import RiskDatasetBuilder
from .data_loader import RiskDataLoader

__version__ = "1.0.0"

__all__ = [
    'RiskCalculator',
    'RiskDatasetBuilder',
    'RiskDataLoader',
]
