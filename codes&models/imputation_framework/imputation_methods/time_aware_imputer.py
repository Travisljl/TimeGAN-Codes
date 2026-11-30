"""
支持时间特征的插补器基类

扩展BaseImputer以支持时间相关的插补方法
"""

from abc import ABC, abstractmethod
import numpy as np
from .base_imputer import BaseImputer


class TimeAwareImputer(BaseImputer):
    """支持时间特征的插补器抽象基类"""
    
    def __init__(self):
        """初始化时间感知插补器"""
        super().__init__()
    
    @abstractmethod
    def fit(self, X: np.ndarray, observed_mask: np.ndarray, time_feature: np.ndarray = None):
        """
        在观测数据上拟合插补模型（支持时间特征）
        
        Args:
            X: 数据矩阵，shape=(n_samples, n_features)，缺失位置为NaN
            observed_mask: 观测掩码，shape=(n_samples, n_features)，True=有观测值
            time_feature: 时间特征向量，shape=(n_samples, 1)，如pseudo_time
        
        Returns:
            self
        """
        pass
    
    @abstractmethod
    def transform(self, X: np.ndarray, missing_mask: np.ndarray, time_feature: np.ndarray = None) -> np.ndarray:
        """
        对缺失值进行插补（支持时间特征）
        
        Args:
            X: 数据矩阵，shape=(n_samples, n_features)，缺失位置为NaN
            missing_mask: 缺失掩码，shape=(n_samples, n_features)，True=需插补
            time_feature: 时间特征向量，shape=(n_samples, 1)
        
        Returns:
            插补后的完整矩阵，shape=(n_samples, n_features)
        """
        pass
    
    def fit_transform(
        self, 
        X: np.ndarray, 
        observed_mask: np.ndarray, 
        missing_mask: np.ndarray,
        time_feature: np.ndarray = None
    ) -> np.ndarray:
        """
        拟合并转换（便捷方法）
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码
            missing_mask: 缺失掩码
            time_feature: 时间特征
        
        Returns:
            插补后的数据
        """
        self.fit(X, observed_mask, time_feature)
        return self.transform(X, missing_mask, time_feature)
