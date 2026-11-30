"""
MICE (多重插补链式方程) 插补方法

使用sklearn的IterativeImputer实现
"""

import numpy as np
from .base_imputer import BaseImputer


class MICEImputer(BaseImputer):
    """MICE插补器（使用sklearn.impute.IterativeImputer）"""
    
    def __init__(self, max_iter=10, n_nearest_features=None, random_state=42):
        """
        初始化MICE插补器
        
        Args:
            max_iter: 最大迭代次数
            n_nearest_features: 每次使用的最近特征数（None=使用全部）
            random_state: 随机种子
        
        依赖：
            sklearn >= 0.21 (需要experimental中的IterativeImputer)
        """
        super().__init__()
        try:
            from sklearn.experimental import enable_iterative_imputer
            from sklearn.impute import IterativeImputer
        except ImportError:
            raise ImportError(
                "MICEImputer requires sklearn >= 0.21. "
                "Install with: pip install scikit-learn"
            )
        
        self.imputer = IterativeImputer(
            max_iter=max_iter,
            n_nearest_features=n_nearest_features,
            random_state=random_state,
            verbose=0
        )
        self.max_iter = max_iter
        self.random_state = random_state
    
    def fit(self, X: np.ndarray, observed_mask: np.ndarray, time_feature: np.ndarray = None):
        """
        MICE在transform时自动拟合
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码
            time_feature: 时间特征（MICE不使用）
        
        Returns:
            self
        """
        # MICE会在fit_transform时自动拟合
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray, missing_mask: np.ndarray, time_feature: np.ndarray = None) -> np.ndarray:
        """
        使用MICE方法插补缺失值
        
        Args:
            X: 数据矩阵
            missing_mask: 缺失掩码
            time_feature: 时间特征（可选，MICE不使用）
        
        Returns:
            插补后的数据
        """
        if not self.is_fitted:
            raise RuntimeError("Imputer not fitted. Call fit() first.")
        
        # MICE一次性处理所有缺失值
        # 注意：IterativeImputer会自动处理NaN
        X_imputed = self.imputer.fit_transform(X)
        
        return X_imputed
    
    @property
    def name(self) -> str:
        return f"MICE_iter{self.max_iter}"
