"""
LSTM-Attention 风险预测模型

架构：
1. 输入层: (batch, seq_len, input_dim)
2. LSTM层: 提取时序特征
3. Attention层: 加权聚合各时间步
4. 全连接层: 输出风险预测

支持：
- 回归任务: 输出连续风险分数
- 分类任务: 输出风险等级概率（3分类）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class SelfAttention(nn.Module):
    """自注意力机制"""
    
    def __init__(self, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, attention_dim)
        self.v = nn.Linear(attention_dim, 1, bias=False)
    
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_output: (batch, seq_len, hidden_dim)
        Returns:
            context: (batch, hidden_dim)
            weights: (batch, seq_len)
        """
        energy = torch.tanh(self.W(lstm_output))  # (batch, seq_len, attention_dim)
        scores = self.v(energy).squeeze(-1)       # (batch, seq_len)
        weights = F.softmax(scores, dim=-1)       # (batch, seq_len)
        
        # 加权求和
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (batch, hidden_dim)
        
        return context, weights


class AdditiveAttention(nn.Module):
    """Bahdanau加性注意力"""
    
    def __init__(self, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.W_q = nn.Linear(hidden_dim, attention_dim)
        self.W_k = nn.Linear(hidden_dim, attention_dim)
        self.v = nn.Linear(attention_dim, 1, bias=False)
    
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_output: (batch, seq_len, hidden_dim)
        Returns:
            context: (batch, hidden_dim)
            weights: (batch, seq_len)
        """
        # 使用最后一个时间步作为query
        query = lstm_output[:, -1:, :]  # (batch, 1, hidden_dim)
        keys = lstm_output              # (batch, seq_len, hidden_dim)
        
        q = self.W_q(query)             # (batch, 1, attention_dim)
        k = self.W_k(keys)              # (batch, seq_len, attention_dim)
        
        energy = torch.tanh(q + k)      # (batch, seq_len, attention_dim)
        scores = self.v(energy).squeeze(-1)  # (batch, seq_len)
        weights = F.softmax(scores, dim=-1)
        
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)
        
        return context, weights


class ScaledDotProductAttention(nn.Module):
    """缩放点积注意力"""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.scale = hidden_dim ** 0.5
    
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_output: (batch, seq_len, hidden_dim)
        Returns:
            context: (batch, hidden_dim)
            weights: (batch, seq_len)
        """
        # 使用最后时间步作为query
        query = lstm_output[:, -1:, :]    # (batch, 1, hidden_dim)
        keys = lstm_output                # (batch, seq_len, hidden_dim)
        
        scores = torch.bmm(query, keys.transpose(1, 2)) / self.scale  # (batch, 1, seq_len)
        weights = F.softmax(scores.squeeze(1), dim=-1)                # (batch, seq_len)
        
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)
        
        return context, weights


class LSTMAttentionModel(nn.Module):
    """
    LSTM-Attention 风险预测模型
    
    架构:
    Input -> LSTM -> Attention -> FC layers -> Output
    
    支持:
    - 回归任务: 输出连续风险分数
    - 分类任务: 输出风险等级概率（3分类）
    - 3种注意力机制: self, additive, scaled_dot
    - 单向/双向LSTM
    """
    
    def __init__(
        self,
        input_dim: int = 14,           # 13个元素 + 1个时间特征
        hidden_dim: int = 128,         # LSTM隐藏层维度
        num_layers: int = 2,           # LSTM层数
        attention_dim: int = 64,       # 注意力层维度
        fc_dims: Optional[List[int]] = None,  # 全连接层维度
        num_classes: int = 3,          # 分类任务的类别数
        dropout: float = 0.3,          # Dropout比例
        task_type: str = 'regression', # 'regression' or 'classification'
        bidirectional: bool = True,    # 是否使用双向LSTM
        attention_type: str = 'self'   # 注意力类型: 'self', 'additive', 'scaled_dot'
    ):
        super().__init__()
        
        if fc_dims is None:
            fc_dims = [64, 32]
        
        self.task_type = task_type
        self.hidden_dim = hidden_dim
        self.num_directions = 2 if bidirectional else 1
        self.attention_type = attention_type
        
        # 1. LSTM层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 2. 注意力层
        lstm_output_dim = hidden_dim * self.num_directions
        
        if attention_type == 'self':
            self.attention = SelfAttention(lstm_output_dim, attention_dim)
        elif attention_type == 'additive':
            self.attention = AdditiveAttention(lstm_output_dim, attention_dim)
        elif attention_type == 'scaled_dot':
            self.attention = ScaledDotProductAttention(lstm_output_dim)
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")
        
        # 3. 全连接层
        fc_layers = []
        prev_dim = lstm_output_dim
        for fc_dim in fc_dims:
            fc_layers.extend([
                nn.Linear(prev_dim, fc_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = fc_dim
        
        self.fc = nn.Sequential(*fc_layers)
        
        # 4. 输出层
        if task_type == 'regression':
            self.output_layer = nn.Linear(prev_dim, 1)
        else:  # classification
            self.output_layer = nn.Linear(prev_dim, num_classes)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化模型权重"""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
            elif 'weight' in name and len(param.shape) >= 2:
                nn.init.xavier_uniform_(param)
    
    def forward(
        self, 
        x: torch.Tensor, 
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: (batch, seq_len, input_dim)
            return_attention: 是否返回注意力权重
        
        Returns:
            output: (batch,) for regression, (batch, num_classes) for classification
            attention_weights: (batch, seq_len) if return_attention=True
        """
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim * num_directions)
        
        # Attention
        context, attention_weights = self.attention(lstm_out)  # (batch, hidden_dim * num_directions)
        
        # FC layers
        fc_out = self.fc(context)  # (batch, fc_dims[-1])
        
        # Output
        output = self.output_layer(fc_out)
        
        if self.task_type == 'regression':
            output = output.squeeze(-1)  # (batch,)
        
        if return_attention:
            return output, attention_weights
        return output
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """获取注意力权重（用于可视化）"""
        self.eval()
        with torch.no_grad():
            _, attention_weights = self.forward(x, return_attention=True)
        return attention_weights
    
    def count_parameters(self) -> int:
        """统计可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self) -> str:
        return (
            f"LSTMAttentionModel(\n"
            f"  task_type={self.task_type},\n"
            f"  hidden_dim={self.hidden_dim},\n"
            f"  num_directions={self.num_directions},\n"
            f"  attention_type={self.attention_type},\n"
            f"  parameters={self.count_parameters():,}\n"
            f")"
        )
