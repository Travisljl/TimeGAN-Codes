"""
K近邻插补方法

基于K近邻算法的插补：用最相似的K个样本的均值填补
"""

import numpy as np
from .base_imputer import BaseImputer


class KNNImputer(BaseImputer):
    """K近邻插补器"""
    
    def __init__(self, n_neighbors: int = 5, distance_metric: str = 'euclidean'):
        """
        初始化KNN插补器
        
        Args:
            n_neighbors: 近邻数量
            distance_metric: 距离度量（'euclidean', 'manhattan'）
        """
        super().__init__()
        self.n_neighbors = n_neighbors
        self.distance_metric = distance_metric
        self.X_ref = None
        self.observed_mask_ref = None
    
    def fit(self, X: np.ndarray, observed_mask: np.ndarray):
        """
        存储参考数据（用于计算距离）
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码
        
        Returns:
            self
        """
        self.X_ref = X.copy()
        self.observed_mask_ref = observed_mask.copy()
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
        """
        用KNN方法填补缺失值
        
        Args:
            X: 数据矩阵
            missing_mask: 缺失掩码
        
        Returns:
            插补后的数据
        """
        if not self.is_fitted:
            raise RuntimeError("Imputer not fitted. Call fit() first.")
        
        X_imputed = X.copy()
        n_samples, n_features = X.shape
        
        # 对每个有缺失的样本进行插补
        for i in range(n_samples):
            if not missing_mask[i, :].any():
                continue  # 该样本无缺失，跳过
            
            # 找到该样本缺失的特征
            missing_features = np.where(missing_mask[i, :])[0]
            
            # 找到该样本观测到的特征（用于计算距离）
            observed_features = np.where(~missing_mask[i, :] & ~np.isnan(X[i, :]))[0]
            
            if len(observed_features) == 0:
                # 该样本完全缺失，使用全局均值或列均值
                for j in missing_features:
                    col_values = X[:, j]
                    valid_values = col_values[~np.isnan(col_values)]
                    if len(valid_values) > 0:
                        X_imputed[i, j] = np.mean(valid_values)
                    else:
                        X_imputed[i, j] = 0.0
                continue
            
            # 计算与其他样本的距离（只基于共同观测的特征）
            distances = self._compute_distances(
                X[i, :], X, observed_features, missing_mask[i, :]
            )
            
            # 找到K个最近邻（排除自己）
            distances[i] = np.inf  # 排除自己
            k_nearest_indices = np.argsort(distances)[:self.n_neighbors]
            
            # 对每个缺失特征，用近邻的均值填补
            for j in missing_features:
                # 收集近邻中该特征的观测值
                neighbor_values = []
                for neighbor_idx in k_nearest_indices:
                    if not np.isnan(X[neighbor_idx, j]) and ~missing_mask[neighbor_idx, j]:
                        neighbor_values.append(X[neighbor_idx, j])
                
                if len(neighbor_values) > 0:
                    X_imputed[i, j] = np.mean(neighbor_values)
                else:
                    # 如果近邻中该特征都缺失，使用全局均值
                    col_values = X[:, j]
                    valid_values = col_values[~np.isnan(col_values)]
                    if len(valid_values) > 0:
                        X_imputed[i, j] = np.mean(valid_values)
                    else:
                        X_imputed[i, j] = 0.0
        
        return X_imputed
    
    def _compute_distances(
        self,
        sample: np.ndarray,
        X: np.ndarray,
        common_features: np.ndarray,
        sample_missing_mask: np.ndarray
    ) -> np.ndarray:
        """
        计算样本与所有其他样本的距离
        
        Args:
            sample: 目标样本
            X: 所有样本
            common_features: 共同观测的特征索引
            sample_missing_mask: 目标样本的缺失掩码
        
        Returns:
            距离数组
        """
        n_samples = X.shape[0]
        distances = np.full(n_samples, np.inf)
        
        for i in range(n_samples):
            # 找到两个样本都观测到的特征
            both_observed = common_features[
                ~np.isnan(X[i, common_features])
            ]
            
            if len(both_observed) == 0:
                continue
            
            # 计算距离
            if self.distance_metric == 'euclidean':
                dist = np.sqrt(np.sum((sample[both_observed] - X[i, both_observed]) ** 2))
            elif self.distance_metric == 'manhattan':
                dist = np.sum(np.abs(sample[both_observed] - X[i, both_observed]))
            else:
                raise ValueError(f"Unknown distance metric: {self.distance_metric}")
            
            distances[i] = dist
        
        return distances
    
    @property
    def name(self) -> str:
        return f"KNN{self.n_neighbors}Impute"
