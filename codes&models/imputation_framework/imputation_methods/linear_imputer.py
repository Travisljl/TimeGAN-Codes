"""
线性插值插补方法

基于时间顺序的线性插值
"""

import numpy as np
from scipy.interpolate import interp1d
from .time_aware_imputer import TimeAwareImputer


class LinearImputer(TimeAwareImputer):
    """线性插值插补器（基于时间顺序）"""
    
    def __init__(self, interpolation_type='time_based'):
        """
        初始化线性插值插补器
        
        Args:
            interpolation_type: 插值策略
                - 'time_based': 根据pseudo_time进行线性插值
                - 'per_group': 分组内插值（暂未实现）
        """
        super().__init__()
        self.interpolation_type = interpolation_type
    
    def fit(self, X: np.ndarray, observed_mask: np.ndarray, time_feature: np.ndarray = None):
        """
        线性插值不需要训练
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码
            time_feature: 时间特征
        
        Returns:
            self
        """
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray, missing_mask: np.ndarray, time_feature: np.ndarray = None) -> np.ndarray:
        """
        使用线性插值填补缺失值
        
        Args:
            X: 数据矩阵
            missing_mask: 缺失掩码
            time_feature: 时间特征（必需）
        
        Returns:
            插补后的数据
        """
        if not self.is_fitted:
            raise RuntimeError("Imputer not fitted. Call fit() first.")
        
        if time_feature is None:
            raise ValueError("LinearImputer requires time_feature")
        
        X_imputed = X.copy()
        
        if self.interpolation_type == 'time_based':
            # 按时间排序
            time_vals = time_feature[:, 0]
            sort_idx = np.argsort(time_vals)
            
            # 对每一列进行插值
            for j in range(X.shape[1]):
                col_data_sorted = X[sort_idx, j].copy()
                time_sorted = time_vals[sort_idx]
                
                # 找到非NaN的位置
                valid_mask = ~np.isnan(col_data_sorted)
                
                if valid_mask.sum() < 2:
                    # 如果少于2个有效点，用均值填充
                    if valid_mask.sum() == 1:
                        fill_value = col_data_sorted[valid_mask][0]
                    else:
                        fill_value = 0.0
                    col_data_sorted[~valid_mask] = fill_value
                else:
                    # 使用线性插值
                    valid_times = time_sorted[valid_mask]
                    valid_values = col_data_sorted[valid_mask]
                    
                    # 创建插值函数
                    f = interp1d(
                        valid_times, 
                        valid_values, 
                        kind='linear',
                        bounds_error=False,
                        fill_value='extrapolate'
                    )
                    
                    # 插补缺失位置
                    missing_idx = ~valid_mask
                    if missing_idx.any():
                        col_data_sorted[missing_idx] = f(time_sorted[missing_idx])
                
                # 恢复原顺序
                X_imputed[sort_idx, j] = col_data_sorted
        
        return X_imputed
    
    @property
    def name(self) -> str:
        return f"Linear_{self.interpolation_type}"
