"""
插补方法基类

定义统一的插补方法接口
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseImputer(ABC):
    """插补方法抽象基类"""
    
    def __init__(self):
        """初始化插补器"""
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, X: np.ndarray, observed_mask: np.ndarray):
        """
        在观测数据上拟合插补模型
        
        Args:
            X: 数据矩阵，shape=(n_samples, n_features)，缺失位置为NaN
            observed_mask: 观测掩码，shape=(n_samples, n_features)，True=有观测值
        
        Returns:
            self
        """
        pass
    
    @abstractmethod
    def transform(self, X: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
        """
        对缺失值进行插补
        
        Args:
            X: 数据矩阵，shape=(n_samples, n_features)，缺失位置为NaN
            missing_mask: 缺失掩码，shape=(n_samples, n_features)，True=需插补
        
        Returns:
            插补后的完整矩阵，shape=(n_samples, n_features)
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """返回插补方法名称"""
        pass
    
    def fit_transform(self, X: np.ndarray, observed_mask: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
        """
        拟合并转换（便捷方法）
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码
            missing_mask: 缺失掩码
        
        Returns:
            插补后的数据
        """
        self.fit(X, observed_mask)
        return self.transform(X, missing_mask)
