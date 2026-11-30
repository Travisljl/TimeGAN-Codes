"""
均值插补方法

最简单的插补方法：用各列的均值填补缺失值
"""

import numpy as np
from .base_imputer import BaseImputer


class MeanImputer(BaseImputer):
    """均值插补器"""
    
    def __init__(self):
        """初始化均值插补器"""
        super().__init__()
        self.column_means = None
    
    def fit(self, X: np.ndarray, observed_mask: np.ndarray):
        """
        计算各列的均值（只基于观测值）
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码（True=有观测值，不考虑NaN）
        
        Returns:
            self
        """
        n_features = X.shape[1]
        self.column_means = np.zeros(n_features)
        
        for j in range(n_features):
            # 只使用观测值计算均值（排除NaN）
            col_values = X[:, j]
            mask = observed_mask[:, j] & ~np.isnan(col_values)
            observed_values = col_values[mask]
            
            if len(observed_values) > 0:
                self.column_means[j] = np.mean(observed_values)
            else:
                # 如果该列完全缺失，使用0
                self.column_means[j] = 0.0
        
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
        """
        用列均值填补缺失值
        
        Args:
            X: 数据矩阵
            missing_mask: 缺失掩码
        
        Returns:
            插补后的数据
        """
        if not self.is_fitted:
            raise RuntimeError("Imputer not fitted. Call fit() first.")
        
        # 复制数据
        X_imputed = X.copy()
        
        # 用均值填补
        for j in range(X.shape[1]):
            X_imputed[missing_mask[:, j], j] = self.column_means[j]
        
        return X_imputed
    
    @property
    def name(self) -> str:
        return "MeanImpute"
