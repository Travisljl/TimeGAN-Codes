"""
缺失掩码生成和管理模块

功能：
- 生成原始数据的缺失掩码
- 创建人工遮挡的评估掩码
- 支持多种遮挡策略（随机、按列、分块等）
"""

import numpy as np
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class MaskSet:
    """掩码集合数据类"""
    observed_mask: np.ndarray      # True=原始数据有值
    artificial_mask: np.ndarray    # True=人工遮挡的位置
    evaluation_mask: np.ndarray    # True=需要评估的位置
    full_missing_mask: np.ndarray  # True=所有缺失位置（原始+人工）


class MaskManager:
    """掩码矩阵管理类"""
    
    def __init__(self, data: np.ndarray, verbose: bool = True):
        """
        初始化掩码管理器
        
        Args:
            data: 原始数据矩阵，shape=(n_samples, n_features)
            verbose: 是否打印详细信息
        """
        self.data = data
        self.n_samples, self.n_features = data.shape
        self.verbose = verbose
        
        # 创建原始观测掩码（True表示有值）
        self.observed_mask = ~np.isnan(data)
        self.n_observed = self.observed_mask.sum()
        
        if self.verbose:
            print(f"\n✓ 掩码管理器初始化完成")
            print(f"  数据维度: {self.n_samples} × {self.n_features}")
            print(f"  原始可用值: {self.n_observed} / {data.size} ({self.n_observed/data.size:.2%})")
    
    def create_artificial_missing(
        self,
        missing_rate: float = 0.2,
        random_seed: int = 42,
        only_on_complete: bool = True,
        strategy: str = 'random'
    ) -> MaskSet:
        """
        创建人工遮挡的评估掩码
        
        Args:
            missing_rate: 人工遮挡比例（相对于可遮挡的值）
            random_seed: 随机种子
            only_on_complete: 是否只在原本完整的值上遮挡
            strategy: 遮挡策略 ('random', 'column-wise', 'block')
        
        Returns:
            MaskSet对象，包含所有掩码矩阵
        """
        rng = np.random.RandomState(random_seed)
        
        # 确定可遮挡的位置
        if only_on_complete:
            maskable_positions = self.observed_mask
        else:
            maskable_positions = np.ones_like(self.data, dtype=bool)
        
        # 根据策略生成人工遮挡掩码
        if strategy == 'random':
            artificial_mask = self._random_masking(
                maskable_positions, missing_rate, rng
            )
        elif strategy == 'column-wise':
            artificial_mask = self._column_wise_masking(
                maskable_positions, missing_rate, rng
            )
        elif strategy == 'block':
            artificial_mask = self._block_masking(
                maskable_positions, missing_rate, rng
            )
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        # 创建评估掩码（与人工遮挡掩码相同）
        evaluation_mask = artificial_mask.copy()
        
        # 创建完整缺失掩码（原始缺失 + 人工遮挡）
        full_missing_mask = ~self.observed_mask | artificial_mask
        
        # 统计信息
        n_artificial = artificial_mask.sum()
        n_total_missing = full_missing_mask.sum()
        
        if self.verbose:
            print(f"\n✓ 人工遮挡完成")
            print(f"  遮挡策略: {strategy}")
            print(f"  目标缺失率: {missing_rate:.2%}")
            print(f"  人工遮挡数: {n_artificial}")
            print(f"  实际遮挡率: {n_artificial / maskable_positions.sum():.2%}")
            print(f"  总缺失数: {n_total_missing} / {self.data.size} ({n_total_missing/self.data.size:.2%})")
        
        return MaskSet(
            observed_mask=self.observed_mask,
            artificial_mask=artificial_mask,
            evaluation_mask=evaluation_mask,
            full_missing_mask=full_missing_mask
        )
    
    def _random_masking(
        self,
        maskable_positions: np.ndarray,
        missing_rate: float,
        rng: np.random.RandomState
    ) -> np.ndarray:
        """完全随机遮挡"""
        artificial_mask = np.zeros_like(self.data, dtype=bool)
        
        # 获取可遮挡位置的索引
        valid_indices = np.argwhere(maskable_positions)
        n_valid = len(valid_indices)
        
        # 计算需要遮挡的数量
        n_to_mask = int(n_valid * missing_rate)
        
        if n_to_mask > 0:
            # 随机选择要遮挡的位置
            chosen_indices = rng.choice(n_valid, n_to_mask, replace=False)
            
            for idx in chosen_indices:
                i, j = valid_indices[idx]
                artificial_mask[i, j] = True
        
        return artificial_mask
    
    def _column_wise_masking(
        self,
        maskable_positions: np.ndarray,
        missing_rate: float,
        rng: np.random.RandomState
    ) -> np.ndarray:
        """按列遮挡（每列遮挡相同比例）"""
        artificial_mask = np.zeros_like(self.data, dtype=bool)
        
        for j in range(self.n_features):
            col_maskable = maskable_positions[:, j]
            valid_indices = np.where(col_maskable)[0]
            n_valid = len(valid_indices)
            
            n_to_mask = int(n_valid * missing_rate)
            
            if n_to_mask > 0:
                chosen_indices = rng.choice(n_valid, n_to_mask, replace=False)
                artificial_mask[valid_indices[chosen_indices], j] = True
        
        return artificial_mask
    
    def _block_masking(
        self,
        maskable_positions: np.ndarray,
        missing_rate: float,
        rng: np.random.RandomState,
        block_size: Tuple[int, int] = (5, 2)
    ) -> np.ndarray:
        """分块遮挡（模拟连续缺失模式）"""
        artificial_mask = np.zeros_like(self.data, dtype=bool)
        
        # 简化实现：先随机选择块中心，然后遮挡周围区域
        valid_indices = np.argwhere(maskable_positions)
        n_valid = len(valid_indices)
        n_to_mask = int(n_valid * missing_rate)
        
        block_h, block_w = block_size
        n_blocks = max(1, n_to_mask // (block_h * block_w))
        
        for _ in range(n_blocks):
            # 随机选择块中心
            center_idx = rng.choice(n_valid)
            center_i, center_j = valid_indices[center_idx]
            
            # 遮挡块区域
            i_start = max(0, center_i - block_h // 2)
            i_end = min(self.n_samples, center_i + block_h // 2 + 1)
            j_start = max(0, center_j - block_w // 2)
            j_end = min(self.n_features, center_j + block_w // 2 + 1)
            
            for i in range(i_start, i_end):
                for j in range(j_start, j_end):
                    if maskable_positions[i, j]:
                        artificial_mask[i, j] = True
        
        return artificial_mask
    
    def apply_mask_to_data(
        self,
        data: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        """
        将掩码应用到数据上（将掩码位置设为NaN）
        
        Args:
            data: 原始数据
            mask: 布尔掩码（True=需要遮挡）
        
        Returns:
            遮挡后的数据副本
        """
        masked_data = data.copy()
        masked_data[mask] = np.nan
        return masked_data
