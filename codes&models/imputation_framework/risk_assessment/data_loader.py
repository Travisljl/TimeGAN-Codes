"""
风险预测数据加载器

功能：
1. 加载指定插补方法的风险数据集
2. 支持批次迭代
3. PyTorch和NumPy两种模式
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
from pathlib import Path


class RiskDataLoader:
    """
    风险预测数据加载器
    
    提供统一的数据加载接口，支持：
    - 按split获取数据（train/val/test）
    - 批次迭代
    - PyTorch张量或NumPy数组
    """
    
    def __init__(
        self,
        dataset_dir: str = 'risk_datasets',
        method_name: str = 'TimeGAN_n10',
        batch_size: int = 32,
        shuffle: bool = True,
        use_pytorch: bool = True
    ):
        """
        初始化数据加载器
        
        Args:
            dataset_dir: 数据集目录
            method_name: 插补方法名称
            batch_size: 批大小
            shuffle: 是否打乱（仅训练集）
            use_pytorch: 是否返回PyTorch张量
        """
        self.dataset_dir = Path(dataset_dir)
        self.method_name = method_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.use_pytorch = use_pytorch
        
        # 加载数据集
        self._load_dataset()
    
    def _load_dataset(self):
        """加载数据集"""
        dataset_file = self.dataset_dir / f"{self.method_name}_risk_dataset.csv"
        
        if not dataset_file.exists():
            raise FileNotFoundError(
                f"数据集文件不存在: {dataset_file}\n"
                f"提示: 运行 python build_risk_datasets.py 构造数据集"
            )
        
        self.data = pd.read_csv(dataset_file)
        
        # 识别特征列（排除非特征列）
        exclude_cols = ['sample_id', 'risk_score', 'risk_label', 'split', 'source']
        self.feature_columns = [col for col in self.data.columns 
                               if col not in exclude_cols]
        
        print(f"✓ 加载数据集: {self.method_name}")
        print(f"  特征数: {len(self.feature_columns)} ({', '.join(self.feature_columns[:5])}...)")
        print(f"  样本数: {len(self.data)}")
    
    def get_split(self, split: str = 'train') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        获取指定数据集划分
        
        Args:
            split: 'train', 'val', 'test'
        
        Returns:
            X: 特征矩阵 (n_samples, n_features)
            y_score: 风险分数 (n_samples,)
            y_label: 风险标签 (n_samples,)
        """
        subset = self.data[self.data['split'] == split].copy()
        
        if len(subset) == 0:
            raise ValueError(f"Split '{split}' is empty")
        
        X = subset[self.feature_columns].values
        y_score = subset['risk_score'].values
        y_label = subset['risk_label'].values
        
        if self.use_pytorch:
            try:
                import torch
                X = torch.FloatTensor(X)
                y_score = torch.FloatTensor(y_score)
                y_label = torch.LongTensor(y_label)
            except ImportError:
                print("⚠️  PyTorch未安装，返回NumPy数组")
                self.use_pytorch = False
        
        return X, y_score, y_label
    
    def get_dataloader(self, split: str = 'train'):
        """
        获取PyTorch DataLoader
        
        Args:
            split: 'train', 'val', 'test'
        
        Returns:
            DataLoader对象
        """
        if not self.use_pytorch:
            raise ValueError("get_dataloader需要use_pytorch=True")
        
        try:
            import torch
            from torch.utils.data import TensorDataset, DataLoader
        except ImportError:
            raise ImportError(
                "PyTorch未安装，无法使用get_dataloader\n"
                "安装: pip install torch"
            )
        
        X, y_score, y_label = self.get_split(split)
        
        dataset = TensorDataset(X, y_score, y_label)
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=(self.shuffle and split == 'train'),
            drop_last=False
        )
        
        return dataloader
    
    def iterate_batches(self, split: str = 'train'):
        """
        批次迭代器（NumPy版本）
        
        Args:
            split: 'train', 'val', 'test'
        
        Yields:
            X_batch: (batch_size, n_features)
            y_score_batch: (batch_size,)
            y_label_batch: (batch_size,)
        """
        X, y_score, y_label = self.get_split(split)
        
        # 转为NumPy数组（如果是tensor）
        if self.use_pytorch:
            X = X.numpy()
            y_score = y_score.numpy()
            y_label = y_label.numpy()
        
        n_samples = len(X)
        indices = np.arange(n_samples)
        
        if self.shuffle and split == 'train':
            np.random.shuffle(indices)
        
        for start_idx in range(0, n_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, n_samples)
            batch_indices = indices[start_idx:end_idx]
            
            yield X[batch_indices], y_score[batch_indices], y_label[batch_indices]
    
    def get_statistics(self, split: str = 'train') -> Dict:
        """
        获取数据集统计信息
        
        Args:
            split: 'train', 'val', 'test'
        
        Returns:
            statistics: 统计信息字典
        """
        subset = self.data[self.data['split'] == split]
        
        stats = {
            'n_samples': len(subset),
            'risk_distribution': subset['risk_label'].value_counts().to_dict(),
            'risk_score_stats': {
                'mean': float(subset['risk_score'].mean()),
                'std': float(subset['risk_score'].std()),
                'min': float(subset['risk_score'].min()),
                'max': float(subset['risk_score'].max())
            },
            'feature_stats': {}
        }
        
        # 各特征统计
        for col in self.feature_columns:
            stats['feature_stats'][col] = {
                'mean': float(subset[col].mean()),
                'std': float(subset[col].std())
            }
        
        return stats
    
    @staticmethod
    def load_all_methods(
        dataset_dir: str = 'risk_datasets', 
        **kwargs
    ) -> Dict[str, 'RiskDataLoader']:
        """
        加载所有插补方法的数据加载器
        
        Args:
            dataset_dir: 数据集目录
            **kwargs: 传递给RiskDataLoader的其他参数
        
        Returns:
            loaders: {method_name: RiskDataLoader}
        """
        dataset_dir = Path(dataset_dir)
        dataset_files = list(dataset_dir.glob('*_risk_dataset.csv'))
        
        if len(dataset_files) == 0:
            raise FileNotFoundError(
                f"未找到数据集文件: {dataset_dir}\n"
                f"提示: 运行 python build_risk_datasets.py"
            )
        
        loaders = {}
        for file in dataset_files:
            method_name = file.stem.replace('_risk_dataset', '')
            loaders[method_name] = RiskDataLoader(
                dataset_dir=dataset_dir,
                method_name=method_name,
                **kwargs
            )
        
        print(f"\n✓ 加载了 {len(loaders)} 个方法的数据加载器")
        
        return loaders
    
    def __repr__(self):
        return (f"RiskDataLoader(method={self.method_name}, "
                f"n_samples={len(self.data)}, "
                f"n_features={len(self.feature_columns)})")
