"""
两阶段训练器

第一阶段: 在TimeGAN伪时间序列上预训练
第二阶段: 在真实观测数据上微调标定
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from .model import LSTMAttentionModel


class TwoStageTrainer:
    """
    两阶段训练器
    
    第一阶段: 在TimeGAN伪时间序列上预训练
    第二阶段: 在真实观测数据上微调标定
    """
    
    def __init__(
        self,
        model: LSTMAttentionModel,
        task_type: str = 'regression',
        device: Optional[str] = None,
        output_dir: str = 'lstm_attention_results'
    ):
        """
        Args:
            model: LSTM-Attention模型
            task_type: 任务类型 ('regression' or 'classification')
            device: 计算设备
            output_dir: 输出目录
        """
        self.model = model
        self.task_type = task_type
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        self.model.to(self.device)
        
        # 训练历史
        self.history = {
            'pretrain': {'train_loss': [], 'val_loss': [], 'train_metric': [], 'val_metric': []},
            'finetune': {'train_loss': [], 'val_loss': [], 'train_metric': [], 'val_metric': []}
        }
        
        print(f"TwoStageTrainer initialized")
        print(f"  Device: {self.device}")
        print(f"  Task type: {self.task_type}")
        print(f"  Output dir: {self.output_dir}")
    
    def pretrain(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 10,
        scheduler_patience: int = 5,
        verbose: bool = True
    ) -> float:
        """
        第一阶段: 预训练
        
        在TimeGAN生成的伪时间序列上训练模型
        
        Args:
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            epochs: 训练轮数
            batch_size: 批大小
            lr: 学习率
            weight_decay: 权重衰减
            patience: 早停耐心值
            scheduler_patience: 学习率调度器耐心值
            verbose: 是否打印详细信息
        
        Returns:
            best_val_loss: 最佳验证损失
        """
        if verbose:
            print("\n" + "=" * 80)
            print("Stage 1: Pretraining on TimeGAN pseudo time series")
            print("=" * 80)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # 损失函数
        if self.task_type == 'regression':
            criterion = nn.MSELoss()
        else:
            criterion = nn.CrossEntropyLoss()
        
        # 优化器
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=scheduler_patience
        )
        
        # 早停
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            # 训练
            train_loss, train_metric = self._train_epoch(train_loader, criterion, optimizer)
            
            # 验证
            val_loss, val_metric = self._validate_epoch(val_loader, criterion)
            
            # 记录历史
            self.history['pretrain']['train_loss'].append(train_loss)
            self.history['pretrain']['val_loss'].append(val_loss)
            self.history['pretrain']['train_metric'].append(train_metric)
            self.history['pretrain']['val_metric'].append(val_metric)
            
            # 调度器
            scheduler.step(val_loss)
            
            # 早停检查
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
            
            # 打印进度
            if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
                metric_name = 'RMSE' if self.task_type == 'regression' else 'Acc'
                print(f"  Epoch {epoch+1:3d}/{epochs}: "
                      f"Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                      f"Train {metric_name}={train_metric:.4f}, Val {metric_name}={val_metric:.4f}")
            
            # 早停
            if patience_counter >= patience:
                if verbose:
                    print(f"\n  Early stopping at epoch {epoch+1}")
                break
        
        # 恢复最佳模型
        if best_model_state:
            self.model.load_state_dict(best_model_state)
            self.model.to(self.device)
        
        # 保存预训练模型
        pretrain_path = self.output_dir / 'pretrained_model.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'epoch': epoch + 1,
            'val_loss': best_val_loss,
            'history': self.history['pretrain']
        }, pretrain_path)
        
        if verbose:
            print(f"\n  Pretrain complete, model saved: {pretrain_path}")
            print(f"  Best validation loss: {best_val_loss:.4f}")
        
        return best_val_loss
    
    def finetune(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset,
        epochs: int = 50,
        batch_size: int = 16,
        lr: float = 1e-4,           # 较小的学习率
        weight_decay: float = 1e-4,
        patience: int = 10,
        freeze_lstm_layers: int = 0,  # 冻结前N层LSTM
        verbose: bool = True
    ) -> float:
        """
        第二阶段: 微调标定
        
        在真实观测数据上微调模型
        
        Args:
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            epochs: 训练轮数
            batch_size: 批大小
            lr: 学习率（较小）
            weight_decay: 权重衰减
            patience: 早停耐心值
            freeze_lstm_layers: 冻结的LSTM层数
            verbose: 是否打印详细信息
        
        Returns:
            best_val_loss: 最佳验证损失
        """
        if verbose:
            print("\n" + "=" * 80)
            print("Stage 2: Finetuning on real observation data")
            print("=" * 80)
        
        # 可选: 冻结部分LSTM层
        if freeze_lstm_layers > 0:
            self._freeze_lstm_layers(freeze_lstm_layers)
            if verbose:
                print(f"  Frozen first {freeze_lstm_layers} LSTM layer(s)")
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # 损失函数
        if self.task_type == 'regression':
            criterion = nn.MSELoss()
        else:
            criterion = nn.CrossEntropyLoss()
        
        # 优化器（使用较小学习率）
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # 早停
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            # 训练
            train_loss, train_metric = self._train_epoch(train_loader, criterion, optimizer)
            
            # 验证
            val_loss, val_metric = self._validate_epoch(val_loader, criterion)
            
            # 记录历史
            self.history['finetune']['train_loss'].append(train_loss)
            self.history['finetune']['val_loss'].append(val_loss)
            self.history['finetune']['train_metric'].append(train_metric)
            self.history['finetune']['val_metric'].append(val_metric)
            
            # 调度器
            scheduler.step()
            
            # 早停检查
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
            
            # 打印进度
            if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
                metric_name = 'RMSE' if self.task_type == 'regression' else 'Acc'
                print(f"  Epoch {epoch+1:3d}/{epochs}: "
                      f"Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                      f"Train {metric_name}={train_metric:.4f}, Val {metric_name}={val_metric:.4f}")
            
            if patience_counter >= patience:
                if verbose:
                    print(f"\n  Early stopping at epoch {epoch+1}")
                break
        
        # 恢复最佳模型
        if best_model_state:
            self.model.load_state_dict(best_model_state)
            self.model.to(self.device)
        
        # 保存微调后模型
        finetune_path = self.output_dir / 'finetuned_model.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'epoch': epoch + 1,
            'val_loss': best_val_loss,
            'history': self.history['finetune']
        }, finetune_path)
        
        # 保存完整历史
        self._save_history()
        
        if verbose:
            print(f"\n  Finetune complete, model saved: {finetune_path}")
            print(f"  Best validation loss: {best_val_loss:.4f}")
        
        return best_val_loss
    
    def _train_epoch(
        self, 
        loader: DataLoader, 
        criterion: nn.Module, 
        optimizer: optim.Optimizer
    ) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        for X, y_score, y_label in loader:
            X = X.to(self.device)
            if self.task_type == 'regression':
                target = y_score.squeeze().to(self.device)
            else:
                target = y_label.squeeze().to(self.device)
            
            optimizer.zero_grad()
            output = self.model(X)
            
            loss = criterion(output, target)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            all_preds.append(output.detach().cpu())
            all_targets.append(target.detach().cpu())
        
        avg_loss = total_loss / len(loader)
        metric = self._compute_metric(torch.cat(all_preds), torch.cat(all_targets))
        
        return avg_loss, metric
    
    def _validate_epoch(
        self, 
        loader: DataLoader, 
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for X, y_score, y_label in loader:
                X = X.to(self.device)
                if self.task_type == 'regression':
                    target = y_score.squeeze().to(self.device)
                else:
                    target = y_label.squeeze().to(self.device)
                
                output = self.model(X)
                loss = criterion(output, target)
                
                total_loss += loss.item()
                all_preds.append(output.cpu())
                all_targets.append(target.cpu())
        
        avg_loss = total_loss / len(loader)
        metric = self._compute_metric(torch.cat(all_preds), torch.cat(all_targets))
        
        return avg_loss, metric
    
    def _compute_metric(self, preds: torch.Tensor, targets: torch.Tensor) -> float:
        """计算评估指标"""
        if self.task_type == 'regression':
            # RMSE
            mse = F.mse_loss(preds, targets)
            return torch.sqrt(mse).item()
        else:
            # Accuracy
            pred_labels = preds.argmax(dim=1)
            accuracy = (pred_labels == targets).float().mean()
            return accuracy.item()
    
    def _freeze_lstm_layers(self, n_layers: int):
        """冻结前N层LSTM"""
        for name, param in self.model.lstm.named_parameters():
            # LSTM参数名格式: weight_ih_l0, weight_hh_l0, bias_ih_l0, ...
            if '_l' in name:
                layer_idx = int(name.split('_l')[1].split('_')[0])
                if layer_idx < n_layers:
                    param.requires_grad = False
    
    def _save_history(self):
        """保存训练历史"""
        history_path = self.output_dir / 'training_log.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"  Training history saved: {history_path}")
    
    def evaluate(
        self, 
        test_dataset: Dataset, 
        batch_size: int = 32
    ) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            test_dataset: 测试数据集
            batch_size: 批大小
        
        Returns:
            metrics: 评估指标字典
        """
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        self.model.eval()
        all_preds = []
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for X, y_score, y_label in test_loader:
                X = X.to(self.device)
                output = self.model(X)
                
                all_preds.append(output.cpu())
                all_scores.append(y_score.squeeze())
                all_labels.append(y_label.squeeze())
        
        preds = torch.cat(all_preds)
        scores = torch.cat(all_scores)
        labels = torch.cat(all_labels)
        
        metrics = {}
        
        if self.task_type == 'regression':
            # 回归指标
            mse = F.mse_loss(preds, scores)
            metrics['mse'] = mse.item()
            metrics['rmse'] = torch.sqrt(mse).item()
            metrics['mae'] = F.l1_loss(preds, scores).item()
            
            # R²
            ss_res = ((preds - scores) ** 2).sum()
            ss_tot = ((scores - scores.mean()) ** 2).sum()
            metrics['r2'] = (1 - ss_res / ss_tot).item()
            
            # Pearson相关系数
            preds_mean = preds.mean()
            scores_mean = scores.mean()
            cov = ((preds - preds_mean) * (scores - scores_mean)).sum()
            std_preds = torch.sqrt(((preds - preds_mean) ** 2).sum())
            std_scores = torch.sqrt(((scores - scores_mean) ** 2).sum())
            metrics['pearson'] = (cov / (std_preds * std_scores)).item()
        else:
            # 分类指标
            pred_labels = preds.argmax(dim=1)
            metrics['accuracy'] = (pred_labels == labels).float().mean().item()
            
            # 各类别准确率
            for c in range(3):
                mask = labels == c
                if mask.sum() > 0:
                    metrics[f'accuracy_class_{c}'] = (pred_labels[mask] == c).float().mean().item()
        
        return metrics
    
    def load_pretrained(self, path: str):
        """加载预训练模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded pretrained model from {path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Val loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
    
    def load_finetuned(self, path: str):
        """加载微调后模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded finetuned model from {path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Val loss: {checkpoint.get('val_loss', 'N/A'):.4f}")
