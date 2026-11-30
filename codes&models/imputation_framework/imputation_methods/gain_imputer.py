"""
GAIN (生成对抗插补网络) 插补方法

基于GAN的缺失值插补方法
参考: Yoon, J., Jordon, J., & Schaar, M. (2018). GAIN: Missing Data Imputation using Generative Adversarial Nets.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from .base_imputer import BaseImputer


class Generator(nn.Module):
    """GAIN生成器"""
    
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),  # input + mask
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x, mask):
        inputs = torch.cat([x, mask], dim=1)
        return self.net(inputs)


class Discriminator(nn.Module):
    """GAIN判别器"""
    
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),  # input + hint
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x, hint):
        inputs = torch.cat([x, hint], dim=1)
        return self.net(inputs)


class GAINImputer(BaseImputer):
    """GAIN插补器"""
    
    def __init__(
        self, 
        hint_rate=0.9, 
        alpha=100, 
        n_epochs=100, 
        batch_size=32,
        hidden_dim=128,
        lr=1e-3,
        device=None
    ):
        """
        初始化GAIN插补器
        
        Args:
            hint_rate: hint向量的观测比例（帮助训练稳定）
            alpha: 重构损失权重
            n_epochs: 训练轮数
            batch_size: 批大小
            hidden_dim: 隐藏层维度
            lr: 学习率
            device: 训练设备（None=自动选择）
        
        依赖:
            torch
        """
        super().__init__()
        self.hint_rate = hint_rate
        self.alpha = alpha
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.hidden_dim = hidden_dim
        self.lr = lr
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.generator = None
        self.discriminator = None
        self.normalization_params = None
    
    def _normalize(self, X):
        """归一化到0-1"""
        X_norm = X.copy()
        mins = np.nanmin(X, axis=0)
        maxs = np.nanmax(X, axis=0)
        ranges = maxs - mins
        ranges[ranges == 0] = 1.0
        
        for j in range(X.shape[1]):
            X_norm[:, j] = (X[:, j] - mins[j]) / ranges[j]
        
        self.normalization_params = {'mins': mins, 'maxs': maxs, 'ranges': ranges}
        return X_norm
    
    def _denormalize(self, X_norm):
        """反归一化"""
        X = X_norm.copy()
        mins = self.normalization_params['mins']
        ranges = self.normalization_params['ranges']
        
        for j in range(X.shape[1]):
            X[:, j] = X_norm[:, j] * ranges[j] + mins[j]
        
        return X
    
    def fit(self, X: np.ndarray, observed_mask: np.ndarray, time_feature: np.ndarray = None):
        """
        训练GAIN模型
        
        Args:
            X: 数据矩阵
            observed_mask: 观测掩码
            time_feature: 时间特征（GAIN不使用）
        
        Returns:
            self
        """
        print(f"  训练GAIN模型 (epochs={self.n_epochs}, batch_size={self.batch_size})...")
        
        # 归一化
        X_norm = self._normalize(X)
        X_filled = np.nan_to_num(X_norm, nan=0.0)  # 暂时用0填充
        
        n_features = X.shape[1]
        
        # 创建模型
        self.generator = Generator(n_features, self.hidden_dim).to(self.device)
        self.discriminator = Discriminator(n_features, self.hidden_dim).to(self.device)
        
        # 优化器
        opt_G = optim.Adam(self.generator.parameters(), lr=self.lr)
        opt_D = optim.Adam(self.discriminator.parameters(), lr=self.lr)
        
        # 转换为tensor
        X_tensor = torch.FloatTensor(X_filled).to(self.device)
        M_tensor = torch.FloatTensor(observed_mask.astype(float)).to(self.device)
        
        dataset = TensorDataset(X_tensor, M_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # 训练循环
        for epoch in range(self.n_epochs):
            for batch_x, batch_m in dataloader:
                batch_size = batch_x.size(0)
                
                # 生成hint向量
                H = torch.zeros_like(batch_m)
                H_probs = torch.rand_like(batch_m)
                H = ((H_probs < self.hint_rate) | (batch_m == 1)).float()
                
                # ==================== 训练判别器 ====================
                G_sample = self.generator(batch_x, batch_m)
                X_hat = batch_m * batch_x + (1 - batch_m) * G_sample
                
                D_prob = self.discriminator(X_hat, H)
                
                D_loss = -torch.mean(
                    batch_m * torch.log(D_prob + 1e-8) + 
                    (1 - batch_m) * torch.log(1 - D_prob + 1e-8)
                )
                
                opt_D.zero_grad()
                D_loss.backward()
                opt_D.step()
                
                # ==================== 训练生成器 ====================
                G_sample = self.generator(batch_x, batch_m)
                X_hat = batch_m * batch_x + (1 - batch_m) * G_sample
                
                D_prob = self.discriminator(X_hat, H)
                
                G_loss_adv = -torch.mean((1 - batch_m) * torch.log(D_prob + 1e-8))
                G_loss_mse = torch.mean((batch_m * (batch_x - G_sample)) ** 2)
                G_loss = G_loss_adv + self.alpha * G_loss_mse
                
                opt_G.zero_grad()
                G_loss.backward()
                opt_G.step()
            
            if (epoch + 1) % 20 == 0:
                print(f"    Epoch {epoch+1}/{self.n_epochs}, D_loss: {D_loss.item():.4f}, G_loss: {G_loss.item():.4f}")
        
        self.is_fitted = True
        print("  GAIN训练完成")
        return self
    
    def transform(self, X: np.ndarray, missing_mask: np.ndarray, time_feature: np.ndarray = None) -> np.ndarray:
        """
        使用训练好的GAIN模型插补缺失值
        
        Args:
            X: 数据矩阵
            missing_mask: 缺失掩码
            time_feature: 时间特征（可选）
        
        Returns:
            插补后的数据
        """
        if not self.is_fitted:
            raise RuntimeError("Imputer not fitted. Call fit() first.")
        
        # 归一化
        X_norm = np.nan_to_num(X, nan=0.0)
        for j in range(X.shape[1]):
            X_norm[:, j] = (X[:, j] - self.normalization_params['mins'][j]) / self.normalization_params['ranges'][j]
        X_norm = np.nan_to_num(X_norm, nan=0.0)
        
        # 转换为tensor
        X_tensor = torch.FloatTensor(X_norm).to(self.device)
        mask_tensor = torch.FloatTensor((~missing_mask).astype(float)).to(self.device)
        
        # 生成插补值
        with torch.no_grad():
            self.generator.eval()
            imputed_tensor = self.generator(X_tensor, mask_tensor)
            imputed_np = imputed_tensor.cpu().numpy()
        
        # 反归一化
        imputed_denorm = self._denormalize(imputed_np)
        
        # 只替换缺失位置
        X_imputed = X.copy()
        X_imputed[missing_mask] = imputed_denorm[missing_mask]
        
        return X_imputed
    
    @property
    def name(self) -> str:
        return f"GAIN_a{self.alpha}"
