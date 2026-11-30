"""
重金属数据缺失值插补实验框架

这是一个用于对比不同插补方法的实验框架，支持：
- 加载和预处理数据
- 人工遮挡机制（可控缺失率和随机种子）
- 统一评估接口（MAE/MSE/RMSE）
- 模块化插补方法集成
- 风险预测数据准备
- LSTM-Attention两阶段训练

"""

from .experiment import ImputationExperiment
from .evaluator import ImputationEvaluator, ImputationResult
from .data_loader import ImputationDataset
from .missing_mask import MaskManager

__version__ = "1.1.0"

__all__ = [
    'ImputationExperiment',
    'ImputationEvaluator',
    'ImputationResult',
    'ImputationDataset',
    'MaskManager',
]
