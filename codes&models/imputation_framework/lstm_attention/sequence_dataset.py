"""
序列数据集模块

用于构造LSTM-Attention模型的时间序列输入：
- TimeGANSequenceDataset: 从TimeGAN生成数据构造序列（预训练用）
- RealDataSequenceDataset: 从真实观测数据构造序列（微调用）
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Optional, List, Tuple
from pathlib import Path
import sys

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from imputation_framework.risk_assessment import RiskCalculator


class TimeGANSequenceDataset(Dataset):
    """
    TimeGAN生成数据的序列数据集
    
    将不同时间点的生成样本组合成时间序列
    用于预训练阶段
    """
    
    def __init__(
        self,
        csv_path: str = '时间条件GAN_生成数据_V2.csv',
        risk_calculator: Optional[RiskCalculator] = None,
        seq_length: int = 6,           # 序列长度（6个时间点）
        target_time: str = 'last',     # 目标风险的时间点: 'last', 'all', 'endpoint'
        normalize: bool = False,       # 是否标准化特征
        random_seed: int = 42
    ):
        """
        Args:
            csv_path: TimeGAN生成数据路径
            risk_calculator: 风险计算器
            seq_length: 序列长度
            target_time: 目标风险计算方式
                - 'last': 使用最后一个时间步的风险
                - 'all': 使用所有时间步的平均风险
                - 'endpoint': 使用t=1.0时刻的风险
            normalize: 是否标准化特征
            random_seed: 随机种子
        """
        np.random.seed(random_seed)
        
        self.df = pd.read_csv(csv_path)
        self.risk_calculator = risk_calculator or RiskCalculator(method='nemerow')
        self.seq_length = seq_length
        self.target_time = target_time
        self.normalize = normalize
        
        # 识别时间点
        self.time_points = sorted(self.df['pseudo_time'].unique())
        
        # 识别特征列（13个重金属元素）
        self.metal_columns = ['Al', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'As', 'Cd', 'Hg', 'Pb']
        
        # 计算标准化参数
        if normalize:
            self._compute_normalization_params()
        
        # 构造序列
        self._build_sequences()
    
    def _compute_normalization_params(self):
        """计算标准化参数"""
        self.feature_mean = self.df[self.metal_columns].mean().values
        self.feature_std = self.df[self.metal_columns].std().values
        self.feature_std[self.feature_std == 0] = 1.0  # 避免除零
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """标准化特征"""
        if not self.normalize:
            return features
        return (features - self.feature_mean) / self.feature_std
    
    def _build_sequences(self):
        """构造时间序列样本"""
        self.sequences = []
        self.risk_scores = []
        self.risk_labels = []
        
        # 按时间点分组
        time_groups = {t: self.df[self.df['pseudo_time'] == t].reset_index(drop=True) 
                       for t in self.time_points}
        
        # 获取每个时间点的样本数
        min_samples = min(len(g) for g in time_groups.values())
        
        # 构造序列（将不同时间点的样本对齐）
        for i in range(min_samples):
            sequence = []
            for t in self.time_points[:self.seq_length]:
                sample = time_groups[t].iloc[i][self.metal_columns].values.astype(np.float32)
                if self.normalize:
                    sample = self._normalize_features(sample)
                time_feature = np.array([t], dtype=np.float32)
                features = np.concatenate([sample, time_feature])
                sequence.append(features)
            
            sequence = np.array(sequence, dtype=np.float32)  # (seq_len, input_dim)
            self.sequences.append(sequence)
            
            # 计算风险
            risk_score = self._compute_target_risk(time_groups, i)
            self.risk_scores.append(risk_score)
            self.risk_labels.append(
                self.risk_calculator.categorize_risk(np.array([risk_score]))[0]
            )
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.risk_scores = np.array(self.risk_scores, dtype=np.float32)
        self.risk_labels = np.array(self.risk_labels, dtype=np.int64)
        
        print(f"TimeGANSequenceDataset: 构造了 {len(self.sequences)} 个序列")
        print(f"  序列形状: {self.sequences.shape}")
        print(f"  风险标签分布: {np.bincount(self.risk_labels)}")
    
    def _compute_target_risk(self, time_groups: dict, sample_idx: int) -> float:
        """计算目标风险分数"""
        if self.target_time == 'last':
            last_t = self.time_points[self.seq_length - 1]
            sample = time_groups[last_t].iloc[sample_idx][self.metal_columns].values
            return self.risk_calculator.calculate_risk(
                sample.reshape(1, -1), self.metal_columns
            )[0]
        elif self.target_time == 'endpoint':
            sample = time_groups[1.0].iloc[sample_idx][self.metal_columns].values
            return self.risk_calculator.calculate_risk(
                sample.reshape(1, -1), self.metal_columns
            )[0]
        else:  # 'all'
            all_risks = []
            for t in self.time_points[:self.seq_length]:
                sample = time_groups[t].iloc[sample_idx][self.metal_columns].values
                r = self.risk_calculator.calculate_risk(
                    sample.reshape(1, -1), self.metal_columns
                )[0]
                all_risks.append(r)
            return np.mean(all_risks)
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.FloatTensor(self.sequences[idx]),
            torch.FloatTensor([self.risk_scores[idx]]),
            torch.LongTensor([self.risk_labels[idx]])
        )
    
    def get_feature_dim(self) -> int:
        """获取特征维度"""
        return self.sequences.shape[-1]  # 13 + 1 = 14


class RealDataSequenceDataset(Dataset):
    """
    真实观测数据的序列数据集
    
    将2210和2306两个时间点的样本配对，构造长度为2的序列
    用于微调阶段
    """
    
    def __init__(
        self,
        data_2210_path: str = '河流2210.xlsx',
        data_2306_path: str = '河流2306.xlsx',
        risk_calculator: Optional[RiskCalculator] = None,
        pair_strategy: str = 'random',  # 'random', 'nearest', 'sequential'
        augment_to_length: Optional[int] = None,  # 如果设置，将序列扩展到指定长度
        normalize: bool = False,
        random_seed: int = 42
    ):
        """
        Args:
            data_2210_path: 2210期数据路径
            data_2306_path: 2306期数据路径
            risk_calculator: 风险计算器
            pair_strategy: 2210和2306样本配对策略
                - 'random': 随机配对
                - 'nearest': 按特征相似度配对
                - 'sequential': 顺序配对
            augment_to_length: 扩展序列长度（通过插值）
            normalize: 是否标准化特征
            random_seed: 随机种子
        """
        np.random.seed(random_seed)
        
        self.risk_calculator = risk_calculator or RiskCalculator(method='nemerow')
        self.augment_to_length = augment_to_length
        self.normalize = normalize
        self.pair_strategy = pair_strategy
        
        # 加载数据
        self.df_2210 = pd.read_excel(data_2210_path)
        self.df_2306 = pd.read_excel(data_2306_path)
        
        # 识别特征列
        self.metal_columns = ['Al', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'As', 'Cd', 'Hg', 'Pb']
        
        # 计算标准化参数
        if normalize:
            self._compute_normalization_params()
        
        # 构造配对
        self._build_pairs(pair_strategy)
    
    def _compute_normalization_params(self):
        """计算标准化参数（使用两期数据）"""
        combined = pd.concat([
            self.df_2210[self.metal_columns],
            self.df_2306[self.metal_columns]
        ], ignore_index=True)
        self.feature_mean = combined.mean().values
        self.feature_std = combined.std().values
        self.feature_std[self.feature_std == 0] = 1.0
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """标准化特征"""
        if not self.normalize:
            return features
        return (features - self.feature_mean) / self.feature_std
    
    def _build_pairs(self, strategy: str):
        """构造2210-2306样本对"""
        self.sequences = []
        self.risk_scores = []
        self.risk_labels = []
        
        n_samples = min(len(self.df_2210), len(self.df_2306))
        
        if strategy == 'random':
            idx_2210 = np.random.permutation(len(self.df_2210))[:n_samples]
            idx_2306 = np.random.permutation(len(self.df_2306))[:n_samples]
        elif strategy == 'sequential':
            idx_2210 = np.arange(n_samples)
            idx_2306 = np.arange(n_samples)
        elif strategy == 'nearest':
            idx_2210, idx_2306 = self._nearest_neighbor_pairing()
            n_samples = len(idx_2210)
        else:
            raise ValueError(f"Unknown pair strategy: {strategy}")
        
        for i, j in zip(idx_2210, idx_2306):
            # 获取样本
            sample_2210 = self.df_2210.iloc[i][self.metal_columns].values.astype(np.float32)
            sample_2306 = self.df_2306.iloc[j][self.metal_columns].values.astype(np.float32)
            
            # 标准化
            if self.normalize:
                sample_2210 = self._normalize_features(sample_2210)
                sample_2306 = self._normalize_features(sample_2306)
            
            # 添加时间特征
            features_2210 = np.concatenate([sample_2210, [0.0]]).astype(np.float32)
            features_2306 = np.concatenate([sample_2306, [1.0]]).astype(np.float32)
            
            if self.augment_to_length:
                # 通过插值扩展序列
                sequence = self._augment_sequence(features_2210, features_2306)
            else:
                sequence = np.array([features_2210, features_2306], dtype=np.float32)
            
            self.sequences.append(sequence)
            
            # 计算风险（使用t=1时刻，即2306期）
            risk_score = self.risk_calculator.calculate_risk(
                self.df_2306.iloc[j][self.metal_columns].values.reshape(1, -1),
                self.metal_columns
            )[0]
            
            self.risk_scores.append(risk_score)
            self.risk_labels.append(
                self.risk_calculator.categorize_risk(np.array([risk_score]))[0]
            )
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.risk_scores = np.array(self.risk_scores, dtype=np.float32)
        self.risk_labels = np.array(self.risk_labels, dtype=np.int64)
        
        print(f"RealDataSequenceDataset: 构造了 {len(self.sequences)} 个序列")
        print(f"  序列形状: {self.sequences.shape}")
        print(f"  配对策略: {self.pair_strategy}")
        print(f"  风险标签分布: {np.bincount(self.risk_labels)}")
    
    def _augment_sequence(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """通过线性插值扩展序列"""
        seq_len = self.augment_to_length
        sequence = []
        for i in range(seq_len):
            alpha = i / (seq_len - 1)
            interpolated = ((1 - alpha) * start + alpha * end).astype(np.float32)
            interpolated[-1] = alpha  # 时间特征
            sequence.append(interpolated)
        return np.array(sequence, dtype=np.float32)
    
    def _nearest_neighbor_pairing(self) -> Tuple[np.ndarray, np.ndarray]:
        """基于特征相似度的最近邻配对"""
        from sklearn.neighbors import NearestNeighbors
        from sklearn.preprocessing import StandardScaler
        
        X_2210 = self.df_2210[self.metal_columns].values
        X_2306 = self.df_2306[self.metal_columns].values
        
        # 标准化
        scaler = StandardScaler()
        X_2210_scaled = scaler.fit_transform(X_2210)
        X_2306_scaled = scaler.transform(X_2306)
        
        # 最近邻
        nn = NearestNeighbors(n_neighbors=1)
        nn.fit(X_2306_scaled)
        distances, indices = nn.kneighbors(X_2210_scaled)
        
        idx_2210 = np.arange(len(self.df_2210))
        idx_2306 = indices.flatten()
        
        return idx_2210, idx_2306
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.FloatTensor(self.sequences[idx]),
            torch.FloatTensor([self.risk_scores[idx]]),
            torch.LongTensor([self.risk_labels[idx]])
        )
    
    def get_feature_dim(self) -> int:
        """获取特征维度"""
        return self.sequences.shape[-1]  # 13 + 1 = 14
    
    def get_seq_length(self) -> int:
        """获取序列长度"""
        return self.sequences.shape[1]
