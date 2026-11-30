"""
TimeGAN插补适配器

使用预训练的TimeGAN V2模型进行缺失值插补
"""

import numpy as np
import torch
from pathlib import Path
import sys
from .time_aware_imputer import TimeAwareImputer


class TimeGANImputer(TimeAwareImputer):
    """TimeGAN插补器（适配用户已训练的V2模型）"""
    
    def __init__(
        self, 
        model_path='time_cond_gan_v2.pth', 
        n_samples_per_point=10,
        data_2210_path='河流2210.xlsx',
        data_2306_path='河流2306.xlsx'
    ):
        """
        初始化TimeGAN插补器
        
        Args:
            model_path: 预训练模型路径
            n_samples_per_point: 每个缺失样本生成多少个候选，取平均
            data_2210_path: 2210数据路径（用于加载归一化参数）
            data_2306_path: 2306数据路径
        
        依赖:
            torch, pandas, 用户的timegan_conditional_v2.py
        """
        super().__init__()
        self.model_path = Path(model_path)
        self.n_samples = n_samples_per_point
        self.data_2210_path = data_2210_path
        self.data_2306_path = data_2306_path
        
        self.generator = None
        self.dataset = None  # 用于归一化和反归一化
        self.LATENT_DIM = None
        self.DEVICE = None
    
    def fit(self, X: np.ndarray, observed_mask: np.ndarray, time_feature: np.ndarray = None):
        """
        加载预训练的TimeGAN模型
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码
            time_feature: 时间特征
        
        Returns:
            self
        """
        print(f"  加载TimeGAN模型: {self.model_path}...")
        
        try:
            # 导入TimeGAN相关模块
            import pandas as pd
            
            # 添加项目根目录到路径
            project_root = Path(__file__).parent.parent.parent
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            
            from timegan_conditional_v2 import (
                GeneratorV2, 
                TimeConditionedDatasetV2, 
                LATENT_DIM, 
                DEVICE
            )
            
            self.LATENT_DIM = LATENT_DIM
            self.DEVICE = DEVICE
            
            # 加载checkpoint
            if not self.model_path.exists():
                raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
            
            checkpoint = torch.load(self.model_path, map_location=DEVICE, weights_only=False)
            
            # 加载数据集以获取归一化参数
            df2210 = pd.read_excel(self.data_2210_path)
            df2306 = pd.read_excel(self.data_2306_path)
            df2210['source'] = '2022-10'
            df2306['source'] = '2023-06'
            self.dataset = TimeConditionedDatasetV2(df2210, df2306)
            
            # 重建生成器
            n_features = X.shape[1]
            self.generator = GeneratorV2(LATENT_DIM, n_features).to(DEVICE)
            self.generator.load_state_dict(checkpoint['G'])
            self.generator.eval()
            
            print(f"  TimeGAN模型加载成功 (特征数={n_features}, latent_dim={LATENT_DIM})")
            
        except ImportError as e:
            raise ImportError(
                f"无法导入TimeGAN模块: {e}\n"
                "请确保timegan_conditional_v2.py在项目根目录"
            )
        except Exception as e:
            raise RuntimeError(f"加载TimeGAN模型失败: {e}")
        
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray, missing_mask: np.ndarray, time_feature: np.ndarray = None) -> np.ndarray:
        """
        使用TimeGAN生成插补值
        
        策略：
        1. 对每个有缺失的样本
        2. 根据其时间点t，生成N个候选样本
        3. 取这N个样本的平均值作为插补值
        4. 只填补缺失位置
        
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
            raise ValueError("TimeGANImputer requires time_feature")
        
        print(f"  使用TimeGAN插补 (每样本生成{self.n_samples}个候选)...")
        
        X_imputed = X.copy()
        n_samples_total = X.shape[0]
        n_imputed = 0
        
        with torch.no_grad():
            for i in range(n_samples_total):
                if not missing_mask[i, :].any():
                    continue  # 该样本无缺失
                
                # 获取该样本的时间点
                t_val = float(time_feature[i, 0])
                t_tensor = torch.full((self.n_samples, 1), t_val, device=self.DEVICE)
                
                # 生成N个候选样本
                z = torch.randn(self.n_samples, self.LATENT_DIM, device=self.DEVICE)
                fake_samples_norm = self.generator(z, t_tensor).cpu().numpy()
                
                # 反归一化到原始尺度
                fake_samples_original = self.dataset.inverse_transform(fake_samples_norm)
                
                # 取平均作为插补值
                avg_sample = np.mean(fake_samples_original, axis=0)
                
                # 只填补缺失位置
                X_imputed[i, missing_mask[i, :]] = avg_sample[missing_mask[i, :]]
                n_imputed += 1
        
        print(f"  TimeGAN插补完成 (插补了{n_imputed}个样本)")
        
        return X_imputed
    
    @property
    def name(self) -> str:
        return f"TimeGAN_n{self.n_samples}"
