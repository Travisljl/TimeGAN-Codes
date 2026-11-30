"""
主要改进：
1. 加入时间平滑约束，提升演化连续性
2. 针对Hg等难拟合元素的特殊处理
3. 增强条件控制的有效性
4. 改进边界对齐策略
5. 添加梯度惩罚和谱归一化提升训练稳定性
"""

from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# 超参数配置（优化版）
# -------------------------------------------------------------
BATCH_SIZE = 32           # 减小batch提升稳定性
LR_G = 2e-5              # 更保守的学习率
LR_D = 2e-5
LATENT_DIM = 256         # 增加噪声维度提升多样性
HIDDEN_UNITS = 512       # 增加网络容量
N_EPOCHS = 2000          # 增加训练轮数
N_CRITIC = 5             # 判别器训练频率
LAMBDA_GP = 10           # 梯度惩罚权重
LAMBDA_SMOOTH = 0.4      # 时间平滑约束权重（调整）
LAMBDA_BOUNDARY = 0.8    # 边界对齐权重（调整）
LAMBDA_TAIL = 0.8        # 尾部损失权重（新增）
LAMBDA_CORR = 0.3        # 相关性正则化权重（新增）
LAMBDA_MAIN = 0.7        # 主控元素权重占比（新增）
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = Path(".")
FILE_2210 = DATA_DIR / "河流2210.xlsx"
FILE_2306 = DATA_DIR / "河流2306.xlsx"

# -------------------------------------------------------------
# 数据集（改进的归一化策略）
# -------------------------------------------------------------
class TimeConditionedDatasetV2(Dataset):
    """改进版数据集，针对不同元素采用不同的归一化策略"""
    def __init__(self, df_2210: pd.DataFrame, df_2306: pd.DataFrame):
        df_2210 = df_2210.copy(); df_2210["pseudo_time"] = 0.0
        df_2306 = df_2306.copy(); df_2306["pseudo_time"] = 1.0
        self.data = pd.concat([df_2210, df_2306], ignore_index=True)
        
        self.features = self.data.drop(columns=["pseudo_time", "source"], errors="ignore").values.astype(np.float32)
        self.times = self.data["pseudo_time"].values.astype(np.float32)[:, None]
        self.feature_names = self.data.drop(columns=["pseudo_time", "source"], errors="ignore").columns.tolist()
        
        # 针对不同元素使用不同的归一化策略
        self.features_normalized = np.zeros_like(self.features)
        self.norm_params = {}
        
        # 元素分类
        special_elements = ['Hg', 'As', 'Cd']  # 难拟合元素
        main_elements = ['Al', 'Fe', 'Mn']     # 主控元素
        
        for i, col in enumerate(self.feature_names):
            if col == 'Hg':
                # Hg使用log-log变换（更强的压缩）
                transformed = np.log1p(np.log1p(self.features[:, i]))
                self.norm_params[col] = {'type': 'loglog'}
            elif col in ['As', 'Cd']:
                # As/Cd使用幂变换（降低幂次）
                transformed = np.power(self.features[:, i] + 1e-8, 0.25)
                self.norm_params[col] = {'type': 'power', 'power': 0.25}
            elif col in main_elements:
                # 主控元素使用标准化（保留更多方差信息）
                mean_val = self.features[:, i].mean()
                std_val = self.features[:, i].std()
                transformed = (self.features[:, i] - mean_val) / (std_val + 1e-6)
                self.norm_params[col] = {'type': 'standard', 'mean': mean_val, 'std': std_val}
            else:
                # 其他元素使用log1p
                transformed = np.log1p(self.features[:, i])
                self.norm_params[col] = {'type': 'log'}
            
            # 归一化到0-1
            min_val = transformed.min()
            max_val = transformed.max()
            normalized = (transformed - min_val) / (max_val - min_val + 1e-8)
            
            self.features_normalized[:, i] = normalized
            self.norm_params[col].update({
                'min': min_val,
                'max': max_val,
                'original_min': self.features[:, i].min(),
                'original_max': self.features[:, i].max()
            })
        
    def __len__(self):
        return len(self.features_normalized)
    
    def __getitem__(self, idx):
        return self.features_normalized[idx], self.times[idx]
    
    def inverse_transform(self, normalized_data):
        """逆变换到原始尺度"""
        original_data = np.zeros_like(normalized_data)
        
        for i, col in enumerate(self.feature_names):
            params = self.norm_params[col]
            
            # 反归一化
            denormalized = normalized_data[:, i] * (params['max'] - params['min']) + params['min']
            
            # 反变换
            if params['type'] == 'loglog':
                original = np.expm1(np.expm1(denormalized))
            elif params['type'] == 'power':
                power = params['power']
                original = np.power(denormalized, 1/power) - 1e-8
            elif params['type'] == 'standard':
                original = denormalized * params['std'] + params['mean']
            else:  # 'log'
                original = np.expm1(denormalized)
            
            # 确保在合理范围内
            original = np.clip(original, a_min=0, a_max=params['original_max'] * 1.5)
            original_data[:, i] = original
        
        return original_data

# -------------------------------------------------------------
# 改进的时间嵌入（增加频率丰富度）
# -------------------------------------------------------------
class EnhancedTimeEmbedding(nn.Module):
    """增强版时间嵌入，更好地捕捉时间特征"""
    def __init__(self, emb_dim: int = 64):
        super().__init__()
        self.emb_dim = emb_dim
        # 使用多个尺度的频率
        freqs = torch.exp(torch.linspace(0, np.log(1e4), emb_dim // 2))
        self.register_buffer('freqs', freqs)
        
        # 可学习的线性投影
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.LeakyReLU(0.2)
        )
    
    def forward(self, t):
        args = t * self.freqs
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.proj(emb)

# -------------------------------------------------------------
# 生成器（增强版）
# -------------------------------------------------------------
class GeneratorV2(nn.Module):
    def __init__(self, noise_dim, out_dim, time_emb_dim=64):
        super().__init__()
        self.time_emb = EnhancedTimeEmbedding(time_emb_dim)
        
        # 使用残差连接和LayerNorm的深度网络
        self.input_layer = nn.Sequential(
            nn.Linear(noise_dim + time_emb_dim, HIDDEN_UNITS),
            nn.LayerNorm(HIDDEN_UNITS),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2)
        )
        
        # 残差块
        self.res_blocks = nn.ModuleList([
            self._make_res_block(HIDDEN_UNITS) for _ in range(3)
        ])
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS // 2),
            nn.LayerNorm(HIDDEN_UNITS // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN_UNITS // 2, out_dim),
            nn.Sigmoid()
        )
    
    def _make_res_block(self, dim):
        return nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
    
    def forward(self, z, t):
        te = self.time_emb(t)
        x = torch.cat([z, te], dim=1)
        x = self.input_layer(x)
        
        # 残差连接
        for res_block in self.res_blocks:
            residual = x
            x = res_block(x)
            x = x + residual
            x = nn.functional.leaky_relu(x, 0.2)
        
        return self.output_layer(x)

# -------------------------------------------------------------
# 判别器（增强版，加入谱归一化）
# -------------------------------------------------------------
class DiscriminatorV2(nn.Module):
    def __init__(self, in_dim, time_emb_dim=64):
        super().__init__()
        self.time_emb = EnhancedTimeEmbedding(time_emb_dim)
        
        # 使用谱归一化提升训练稳定性
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(in_dim + time_emb_dim, HIDDEN_UNITS)),
            nn.LayerNorm(HIDDEN_UNITS),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            spectral_norm(nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS // 2)),
            nn.LayerNorm(HIDDEN_UNITS // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            spectral_norm(nn.Linear(HIDDEN_UNITS // 2, HIDDEN_UNITS // 4)),
            nn.LeakyReLU(0.2),
            
            nn.Linear(HIDDEN_UNITS // 4, 1)
        )
    
    def forward(self, x, t):
        te = self.time_emb(t)
        x = torch.cat([x, te], dim=1)
        return self.net(x)

# -------------------------------------------------------------
# 梯度惩罚（WGAN-GP）
# -------------------------------------------------------------
def compute_gradient_penalty(D, real_samples, fake_samples, time_labels):
    """计算梯度惩罚"""
    alpha = torch.rand(real_samples.size(0), 1, device=DEVICE)
    interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
    
    d_interpolates = D(interpolates, time_labels)
    
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

# -------------------------------------------------------------
# 时间平滑损失（新增）
# -------------------------------------------------------------
def compute_smoothness_loss(G, z_batch, time_points, delta=0.1):
    """
    计算时间平滑损失，确保相邻时间点的生成数据平滑过渡
    """
    # 生成多个时间点的数据
    losses = []
    for i in range(len(time_points) - 1):
        t1 = torch.full((z_batch.size(0), 1), time_points[i], device=DEVICE)
        t2 = torch.full((z_batch.size(0), 1), time_points[i+1], device=DEVICE)
        
        x1 = G(z_batch, t1)
        x2 = G(z_batch, t2)
        
        # L2差异，归一化到时间间隔
        smooth_loss = torch.mean((x2 - x1) ** 2) / (time_points[i+1] - time_points[i])
        losses.append(smooth_loss)
    
    return torch.stack(losses).mean()

# -------------------------------------------------------------
# 边界对齐损失（新增）
# -------------------------------------------------------------
def compute_boundary_loss(G, real_data_0, real_data_1, z_batch):
    """
    确保生成器在t=0和t=1时生成的数据接近真实数据分布
    """
    t_0 = torch.zeros(z_batch.size(0), 1, device=DEVICE)
    t_1 = torch.ones(z_batch.size(0), 1, device=DEVICE)
    
    fake_0 = G(z_batch, t_0)
    fake_1 = G(z_batch, t_1)
    
    # 使用MMD (Maximum Mean Discrepancy) 风格的损失
    loss_0 = torch.mean((fake_0.mean(0) - real_data_0.mean(0)) ** 2)
    loss_1 = torch.mean((fake_1.mean(0) - real_data_1.mean(0)) ** 2)
    
    return (loss_0 + loss_1) / 2

# -------------------------------------------------------------
# 尾部感知损失（新增）
# -------------------------------------------------------------
def compute_tail_loss(G, z_batch, real_data_combined, time_labels, 
                      quantile_threshold=0.90, element_weights=None):
    """
    尾部对齐损失：确保高分位数区间的拟合质量
    
    Args:
        G: 生成器
        z_batch: 噪声输入
        real_data_combined: 真实数据（需包含t=0和t=1）
        time_labels: 时间标签
        quantile_threshold: 分位数阈值（默认P90）
        element_weights: 各元素权重，对难拟合元素加权
    """
    fake_data = G(z_batch, time_labels)
    
    # 计算各元素的P90分位数（在真实数据上）
    real_quantiles = torch.quantile(real_data_combined, quantile_threshold, dim=0)
    
    tail_losses = []
    for i in range(fake_data.shape[1]):
        # 提取尾部样本
        real_tail_mask = real_data_combined[:, i] >= real_quantiles[i]
        fake_tail_mask = fake_data[:, i] >= real_quantiles[i]
        
        # 如果尾部样本存在，计算均值差异
        if real_tail_mask.sum() > 0 and fake_tail_mask.sum() > 0:
            real_tail_mean = real_data_combined[real_tail_mask, i].mean()
            fake_tail_mean = fake_data[fake_tail_mask, i].mean()
            
            # 相对误差（避免量级差异影响）
            tail_loss = torch.abs(fake_tail_mean - real_tail_mean) / (real_tail_mean + 1e-6)
        else:
            tail_loss = torch.tensor(0.0, device=fake_data.device)
        
        # 应用元素权重
        if element_weights is not None:
            tail_loss = tail_loss * element_weights[i]
        
        tail_losses.append(tail_loss)
    
    return torch.stack(tail_losses).mean()

# -------------------------------------------------------------
# 相关性正则化损失（新增）
# -------------------------------------------------------------
def compute_correlation_loss(fake_batch, real_batch):
    """
    相关矩阵对齐损失：保持元素间真实的相关结构
    
    使用Frobenius范数衡量相关矩阵差异
    """
    # 标准化数据
    fake_normalized = (fake_batch - fake_batch.mean(0)) / (fake_batch.std(0) + 1e-6)
    real_normalized = (real_batch - real_batch.mean(0)) / (real_batch.std(0) + 1e-6)
    
    # 计算相关矩阵
    fake_corr = torch.mm(fake_normalized.T, fake_normalized) / fake_normalized.size(0)
    real_corr = torch.mm(real_normalized.T, real_normalized) / real_normalized.size(0)
    
    # Frobenius范数
    corr_loss = torch.norm(fake_corr - real_corr, p='fro')
    
    return corr_loss

# -------------------------------------------------------------
# 训练循环（增强版）
# -------------------------------------------------------------
def train_v2():
    print("🚀 开始训练增强版时间条件GAN (V2)...")
    
    # 加载数据
    df2210 = pd.read_excel(FILE_2210)
    df2210["source"] = "2022-10"
    df2306 = pd.read_excel(FILE_2306)
    df2306["source"] = "2023-06"

    dataset = TimeConditionedDatasetV2(df2210, df2306)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    feat_dim = dataset.features_normalized.shape[1]
    
    # 分离两个时间点的数据用于边界对齐
    real_data_0 = torch.tensor(dataset.features_normalized[dataset.times.flatten() == 0.0], device=DEVICE)
    real_data_1 = torch.tensor(dataset.features_normalized[dataset.times.flatten() == 1.0], device=DEVICE)

    # 初始化模型
    G = GeneratorV2(LATENT_DIM, feat_dim).to(DEVICE)
    D = DiscriminatorV2(feat_dim).to(DEVICE)

    # 优化器
    opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=LR_D, betas=(0.5, 0.999))
    
    # 学习率调度器
    scheduler_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=N_EPOCHS)
    scheduler_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=N_EPOCHS)

    # 定义元素权重（针对难拟合和主控元素）
    TAIL_ELEMENT_WEIGHTS = torch.ones(feat_dim, device=DEVICE)
    difficult_indices = [dataset.feature_names.index(e) 
                         for e in ['Hg', 'As', 'Cd'] 
                         if e in dataset.feature_names]
    for idx in difficult_indices:
        TAIL_ELEMENT_WEIGHTS[idx] = 3.0  # 3倍权重
    
    MAIN_ELEMENT_WEIGHTS = torch.ones(feat_dim, device=DEVICE)
    main_indices = [dataset.feature_names.index(e) 
                    for e in ['Al', 'Fe', 'Mn'] 
                    if e in dataset.feature_names]
    for idx in main_indices:
        MAIN_ELEMENT_WEIGHTS[idx] = 2.0  # 2倍权重
    
    # 训练历史（新增损失）
    loss_history = {
        'G': [], 'D': [], 'G_adv': [], 'G_smooth': [], 
        'G_boundary': [], 'G_tail': [], 'G_corr': [], 'GP': []
    }

    print(f"✅ 初始化完成 - 特征维度: {feat_dim}, 设备: {DEVICE}")
    print(f"📊 训练参数: Batch={BATCH_SIZE}, LR={LR_G}, Epochs={N_EPOCHS}")
    print(f"🔧 损失权重: λ_smooth={LAMBDA_SMOOTH}, λ_boundary={LAMBDA_BOUNDARY}, "
          f"λ_tail={LAMBDA_TAIL}, λ_corr={LAMBDA_CORR}, λ_gp={LAMBDA_GP}")
    
    for epoch in range(N_EPOCHS):
        G.train()
        D.train()
        
        epoch_loss_G = []
        epoch_loss_D = []
        epoch_loss_G_adv = []
        epoch_loss_smooth = []
        epoch_loss_boundary = []
        epoch_loss_tail = []
        epoch_loss_corr = []
        epoch_loss_gp = []
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{N_EPOCHS}") if (epoch % 10 == 0) else loader
        
        for real_x, real_t in pbar:
            real_x = real_x.to(DEVICE)
            real_t = real_t.to(DEVICE)
            bs = real_x.size(0)
            
            # =================== 训练判别器（加入主控元素权重）===================
            for _ in range(N_CRITIC):
                z = torch.randn(bs, LATENT_DIM, device=DEVICE)
                fake_x = G(z, real_t).detach()
                
                # 主控元素加权
                fake_x_weighted = fake_x * MAIN_ELEMENT_WEIGHTS.unsqueeze(0)
                real_x_weighted = real_x * MAIN_ELEMENT_WEIGHTS.unsqueeze(0)
                
                # WGAN损失（混合加权和非加权）
                D_real = D(real_x, real_t)
                D_fake = D(fake_x, real_t)
                D_real_weighted = D(real_x_weighted, real_t)
                D_fake_weighted = D(fake_x_weighted, real_t)
                
                # 梯度惩罚
                gp = compute_gradient_penalty(D, real_x, fake_x, real_t)
                
                # 混合损失
                D_loss = (LAMBDA_MAIN * (-torch.mean(D_real_weighted) + torch.mean(D_fake_weighted)) +
                          (1 - LAMBDA_MAIN) * (-torch.mean(D_real) + torch.mean(D_fake)) +
                          LAMBDA_GP * gp)
                
                opt_D.zero_grad()
                D_loss.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                opt_D.step()
                
                epoch_loss_gp.append(gp.item())
            
            # =================== 训练生成器（新增损失）===================
            z = torch.randn(bs, LATENT_DIM, device=DEVICE)
            fake_x = G(z, real_t)
            
            # 对抗损失
            G_loss_adv = -torch.mean(D(fake_x, real_t))
            
            # 时间平滑损失
            time_points_sample = [0.0, 0.33, 0.67, 1.0]
            G_loss_smooth = compute_smoothness_loss(G, z, time_points_sample)
            
            # 边界对齐损失
            if len(epoch_loss_G) % 5 == 0:
                z_boundary = torch.randn(min(bs, real_data_0.size(0)), LATENT_DIM, device=DEVICE)
                G_loss_boundary = compute_boundary_loss(G, real_data_0, real_data_1, z_boundary)
            else:
                G_loss_boundary = torch.tensor(0.0, device=DEVICE)
            
            # 尾部损失（新增）
            real_combined_batch = torch.cat([
                real_data_0[torch.randint(0, len(real_data_0), (bs//2,))],
                real_data_1[torch.randint(0, len(real_data_1), (bs//2,))]
            ], dim=0)
            G_loss_tail = compute_tail_loss(G, z, real_combined_batch, real_t, 
                                             quantile_threshold=0.90,
                                             element_weights=TAIL_ELEMENT_WEIGHTS)
            
            # 相关性损失（新增，每5个batch计算一次）
            if len(epoch_loss_G) % 5 == 0:
                real_batch_idx = torch.randint(0, len(real_combined_batch), (min(bs, 100),))
                real_corr_batch = real_combined_batch[real_batch_idx]
                G_loss_corr = compute_correlation_loss(fake_x, real_corr_batch)
            else:
                G_loss_corr = torch.tensor(0.0, device=DEVICE)
            
            # 总生成器损失
            G_loss = (G_loss_adv + 
                      LAMBDA_SMOOTH * G_loss_smooth + 
                      LAMBDA_BOUNDARY * G_loss_boundary +
                      LAMBDA_TAIL * G_loss_tail +
                      LAMBDA_CORR * G_loss_corr)
            
            opt_G.zero_grad()
            G_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_G.step()
            
            # 记录损失
            epoch_loss_D.append(D_loss.item())
            epoch_loss_G.append(G_loss.item())
            epoch_loss_G_adv.append(G_loss_adv.item())
            epoch_loss_smooth.append(G_loss_smooth.item())
            if G_loss_boundary.item() > 0:
                epoch_loss_boundary.append(G_loss_boundary.item())
            epoch_loss_tail.append(G_loss_tail.item())
            if G_loss_corr.item() > 0:
                epoch_loss_corr.append(G_loss_corr.item())
        
        # 更新学习率
        scheduler_G.step()
        scheduler_D.step()
        
        # 记录历史
        loss_history['G'].append(np.mean(epoch_loss_G))
        loss_history['D'].append(np.mean(epoch_loss_D))
        loss_history['G_adv'].append(np.mean(epoch_loss_G_adv))
        loss_history['G_smooth'].append(np.mean(epoch_loss_smooth))
        loss_history['G_boundary'].append(np.mean(epoch_loss_boundary) if epoch_loss_boundary else 0)
        loss_history['G_tail'].append(np.mean(epoch_loss_tail))
        loss_history['G_corr'].append(np.mean(epoch_loss_corr) if epoch_loss_corr else 0)
        loss_history['GP'].append(np.mean(epoch_loss_gp))

        if (epoch + 1) % 50 == 0:
            print(f"\n📈 Epoch {epoch+1}/{N_EPOCHS}")
            print(f"   D Loss: {loss_history['D'][-1]:.4f} | G Loss: {loss_history['G'][-1]:.4f}")
            print(f"   G_adv: {loss_history['G_adv'][-1]:.4f} | G_smooth: {loss_history['G_smooth'][-1]:.4f}")
            print(f"   G_boundary: {loss_history['G_boundary'][-1]:.4f} | G_tail: {loss_history['G_tail'][-1]:.4f}")
            print(f"   G_corr: {loss_history['G_corr'][-1]:.4f} | GP: {loss_history['GP'][-1]:.4f}")

    # 绘制训练曲线（3x2布局）
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    axes[0, 0].plot(loss_history['G'], label='Generator', alpha=0.7)
    axes[0, 0].plot(loss_history['D'], label='Discriminator', alpha=0.7)
    axes[0, 0].set_title("总体损失")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    
    axes[0, 1].plot(loss_history['G_adv'], label='Adversarial', color='blue', alpha=0.7)
    axes[0, 1].set_title("生成器对抗损失")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    
    axes[1, 0].plot(loss_history['G_smooth'], label='Smoothness', color='green', alpha=0.7)
    axes[1, 0].set_title("时间平滑损失")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Loss")
    
    axes[1, 1].plot(loss_history['G_tail'], label='Tail Loss', color='orange', alpha=0.7)
    axes[1, 1].set_title("尾部对齐损失（新增）")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Loss")
    
    axes[2, 0].plot(loss_history['G_corr'], label='Correlation', color='purple', alpha=0.7)
    axes[2, 0].set_title("相关性损失（新增）")
    axes[2, 0].set_xlabel("Epoch")
    axes[2, 0].set_ylabel("Loss")
    
    axes[2, 1].plot(loss_history['GP'], label='Gradient Penalty', color='red', alpha=0.7)
    axes[2, 1].set_title("梯度惩罚")
    axes[2, 1].set_xlabel("Epoch")
    axes[2, 1].set_ylabel("GP")
    
    plt.tight_layout()
    plt.savefig('时间条件GAN_训练曲线_V2.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✅ 训练曲线已保存: 时间条件GAN_训练曲线_V2.png")

    # 保存模型
    torch.save({
        "G": G.state_dict(), 
        "D": D.state_dict(),
        "norm_params": dataset.norm_params,
        "feature_names": dataset.feature_names,
        "loss_history": loss_history
    }, DATA_DIR / "time_cond_gan_v2.pth")
    
    print(f"✅ 模型已保存: time_cond_gan_v2.pth")
    
    return G, D, dataset

# -------------------------------------------------------------
# 数据生成函数
# -------------------------------------------------------------
def generate_data_v2(model_path, num_samples=500, time_points=None):
    """使用V2模型生成数据"""
    print(f"\n🎯 开始生成数据...")
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    
    # 加载原始数据以获取特征信息
    df2210 = pd.read_excel(FILE_2210)
    df2306 = pd.read_excel(FILE_2306)
    df2210["source"] = "2022-10"
    df2306["source"] = "2023-06"
    temp_dataset = TimeConditionedDatasetV2(df2210, df2306)
    
    # 重建生成器
    feat_dim = len(temp_dataset.feature_names)
    G = GeneratorV2(LATENT_DIM, feat_dim).to(DEVICE)
    G.load_state_dict(checkpoint["G"])
    G.eval()
    
    # 默认时间点
    if time_points is None:
        time_points = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    generated_data_list = []
    
    for time_point in time_points:
        print(f"  生成时间点 {time_point:.2f} 的数据...")
        
        with torch.no_grad():
            z = torch.randn(num_samples, LATENT_DIM, device=DEVICE)
            t = torch.full((num_samples, 1), time_point, device=DEVICE)
            
            fake_data = G(z, t)
            fake_data = fake_data.cpu().numpy()
            
            # 逆变换
            original_scale_data = temp_dataset.inverse_transform(fake_data)
            
            # 创建DataFrame
            df_generated = pd.DataFrame(original_scale_data, columns=temp_dataset.feature_names)
            df_generated["pseudo_time"] = time_point
            df_generated["sample_id"] = range(len(df_generated))
            
            # 时间描述
            if time_point == 0.0:
                df_generated["time_description"] = "2022-10 (原始)"
            elif time_point == 1.0:
                df_generated["time_description"] = "2023-06 (原始)"
            else:
                months_from_start = time_point * 8
                df_generated["time_description"] = f"2022-10 + {months_from_start:.1f}月"
            
            generated_data_list.append(df_generated)
    
    # 合并
    all_generated = pd.concat(generated_data_list, ignore_index=True)
    
    # 保存
    output_file = DATA_DIR / "时间条件GAN_生成数据_V2.xlsx"
    all_generated.to_excel(output_file, index=False)
    print(f"✅ 生成数据已保存: {output_file}")
    
    csv_file = DATA_DIR / "时间条件GAN_生成数据_V2.csv"
    all_generated.to_csv(csv_file, index=False, encoding='utf-8-sig')
    print(f"✅ CSV版本已保存: {csv_file}")
    
    print(f"\n📊 生成数据统计:")
    print(f"   总样本数: {len(all_generated)}")
    print(f"   时间点数: {len(time_points)}")
    print(f"   每时间点样本数: {num_samples}")
    
    return all_generated

if __name__ == "__main__":
    print("=" * 70)
    print("🚀 时间条件GAN - 增强版 V2")
    print("=" * 70)
    print("\n主要改进:")
    print("  ✓ 时间平滑约束 - 提升演化连续性")
    print("  ✓ 边界对齐损失 - 改善端点拟合")
    print("  ✓ 针对Hg等元素的特殊归一化")
    print("  ✓ 谱归一化 + 梯度惩罚 - 提升训练稳定性")
    print("  ✓ 残差连接 - 增强网络表达能力")
    print("=" * 70 + "\n")
    
    # 训练
    train_v2()
    
    # 生成数据
    print("\n" + "=" * 70)
    generated_data = generate_data_v2(
        model_path=DATA_DIR / "time_cond_gan_v2.pth",
        num_samples=300,
        time_points=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    )
    
    print("\n" + "=" * 70)
    print("✅ 全部完成！")
    print("=" * 70)
