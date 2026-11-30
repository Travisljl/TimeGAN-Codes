#!/usr/bin/env python3
"""
训练策略对比脚本

对比不同训练策略的效果:
1. pretrain_only: 仅在TimeGAN数据上预训练
2. real_only: 仅在真实数据上训练（从头开始）
3. two_stage: 预训练 + 微调（标准两阶段）
4. two_stage_freeze: 预训练 + 微调（冻结部分LSTM层）

使用方法:
    python compare_training_strategies.py
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).parent))

from imputation_framework.risk_assessment import RiskCalculator
from imputation_framework.lstm_attention import (
    LSTMAttentionModel,
    TimeGANSequenceDataset,
    RealDataSequenceDataset,
    TwoStageTrainer
)


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(args):
    """创建新模型"""
    return LSTMAttentionModel(
        input_dim=14,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        attention_dim=args.attention_dim,
        fc_dims=[64, 32],
        num_classes=3,
        dropout=args.dropout,
        task_type=args.task_type,
        bidirectional=args.bidirectional,
        attention_type=args.attention_type
    )


def run_strategy(
    strategy_name: str,
    args,
    pretrain_train,
    pretrain_val,
    finetune_train,
    finetune_val,
    finetune_test
):
    """运行单个训练策略"""
    print(f"\n{'='*60}")
    print(f"Strategy: {strategy_name}")
    print('='*60)
    
    # 重新设置随机种子确保可重复性
    set_seed(args.seed)
    
    # 创建新模型
    model = create_model(args)
    
    # 创建训练器
    output_dir = Path(args.output_dir) / strategy_name
    trainer = TwoStageTrainer(
        model=model,
        task_type=args.task_type,
        output_dir=str(output_dir)
    )
    
    results = {'strategy': strategy_name}
    
    if strategy_name == 'pretrain_only':
        # 仅预训练
        trainer.pretrain(
            train_dataset=pretrain_train,
            val_dataset=pretrain_val,
            epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            lr=args.pretrain_lr,
            patience=args.patience,
            verbose=True
        )
        # 在真实验证集上评估
        eval_metrics = trainer.evaluate(finetune_test)
        
    elif strategy_name == 'real_only':
        # 仅真实数据训练（从头开始）
        trainer.finetune(
            train_dataset=finetune_train,
            val_dataset=finetune_val,
            epochs=args.finetune_epochs,
            batch_size=max(8, args.batch_size // 2),
            lr=args.pretrain_lr,  # 使用较大学习率
            patience=args.patience,
            verbose=True
        )
        eval_metrics = trainer.evaluate(finetune_test)
        
    elif strategy_name == 'two_stage':
        # 标准两阶段
        trainer.pretrain(
            train_dataset=pretrain_train,
            val_dataset=pretrain_val,
            epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            lr=args.pretrain_lr,
            patience=args.patience,
            verbose=True
        )
        trainer.finetune(
            train_dataset=finetune_train,
            val_dataset=finetune_val,
            epochs=args.finetune_epochs,
            batch_size=max(8, args.batch_size // 2),
            lr=args.finetune_lr,
            patience=args.patience,
            freeze_lstm_layers=0,
            verbose=True
        )
        eval_metrics = trainer.evaluate(finetune_test)
        
    elif strategy_name == 'two_stage_freeze':
        # 两阶段 + 冻结LSTM层
        trainer.pretrain(
            train_dataset=pretrain_train,
            val_dataset=pretrain_val,
            epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            lr=args.pretrain_lr,
            patience=args.patience,
            verbose=True
        )
        trainer.finetune(
            train_dataset=finetune_train,
            val_dataset=finetune_val,
            epochs=args.finetune_epochs,
            batch_size=max(8, args.batch_size // 2),
            lr=args.finetune_lr,
            patience=args.patience,
            freeze_lstm_layers=1,  # 冻结第一层LSTM
            verbose=True
        )
        eval_metrics = trainer.evaluate(finetune_test)
    
    results.update(eval_metrics)
    
    return results


def main(args):
    print("=" * 80)
    print("Training Strategy Comparison")
    print("=" * 80)
    
    set_seed(args.seed)
    
    # 初始化风险计算器
    risk_calculator = RiskCalculator(method='nemerow')
    
    # ================================================================
    # 准备数据
    # ================================================================
    print("\n" + "-" * 60)
    print("Preparing datasets...")
    
    # 预训练数据
    pretrain_dataset = TimeGANSequenceDataset(
        csv_path='时间条件GAN_生成数据_V2.csv',
        risk_calculator=risk_calculator,
        seq_length=6,
        target_time='last',
        random_seed=args.seed
    )
    
    indices = list(range(len(pretrain_dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=args.seed)
    pretrain_train = Subset(pretrain_dataset, train_idx)
    pretrain_val = Subset(pretrain_dataset, val_idx)
    
    # 微调数据（需要划分为train/val/test）
    finetune_dataset = RealDataSequenceDataset(
        data_2210_path='河流2210.xlsx',
        data_2306_path='河流2306.xlsx',
        risk_calculator=risk_calculator,
        pair_strategy='random',
        augment_to_length=6 if args.augment_real else None,
        random_seed=args.seed
    )
    
    indices = list(range(len(finetune_dataset)))
    train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=args.seed)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=args.seed)
    
    finetune_train = Subset(finetune_dataset, train_idx)
    finetune_val = Subset(finetune_dataset, val_idx)
    finetune_test = Subset(finetune_dataset, test_idx)
    
    print(f"  Pretrain: {len(pretrain_train)} train, {len(pretrain_val)} val")
    print(f"  Finetune: {len(finetune_train)} train, {len(finetune_val)} val, {len(finetune_test)} test")
    
    # ================================================================
    # 运行各种策略
    # ================================================================
    strategies = ['pretrain_only', 'real_only', 'two_stage', 'two_stage_freeze']
    all_results = []
    
    for strategy in strategies:
        results = run_strategy(
            strategy_name=strategy,
            args=args,
            pretrain_train=pretrain_train,
            pretrain_val=pretrain_val,
            finetune_train=finetune_train,
            finetune_val=finetune_val,
            finetune_test=finetune_test
        )
        all_results.append(results)
    
    # ================================================================
    # 生成对比表
    # ================================================================
    print("\n" + "=" * 80)
    print("Strategy Comparison Results")
    print("=" * 80)
    
    df = pd.DataFrame(all_results)
    df = df.set_index('strategy')
    
    # 格式化输出
    print("\n" + df.to_string())
    
    # 保存结果
    output_path = Path(args.output_dir) / 'strategy_comparison.csv'
    df.to_csv(output_path)
    print(f"\nResults saved to: {output_path}")
    
    # 找出最佳策略
    if args.task_type == 'regression':
        best_strategy = df['rmse'].idxmin()
        best_rmse = df.loc[best_strategy, 'rmse']
        print(f"\nBest strategy: {best_strategy} (RMSE: {best_rmse:.4f})")
    else:
        best_strategy = df['accuracy'].idxmax()
        best_acc = df.loc[best_strategy, 'accuracy']
        print(f"\nBest strategy: {best_strategy} (Accuracy: {best_acc:.4f})")
    
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Compare different training strategies',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 数据参数
    parser.add_argument('--augment_real', action='store_true',
                       help='Augment real data sequences to length 6')
    
    # 模型参数
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--attention_dim', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--bidirectional', action='store_true', default=True)
    parser.add_argument('--attention_type', type=str, default='self',
                       choices=['self', 'additive', 'scaled_dot'])
    parser.add_argument('--task_type', type=str, default='regression',
                       choices=['regression', 'classification'])
    
    # 训练参数
    parser.add_argument('--pretrain_epochs', type=int, default=50)
    parser.add_argument('--finetune_epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--pretrain_lr', type=float, default=1e-3)
    parser.add_argument('--finetune_lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=10)
    
    # 其他
    parser.add_argument('--output_dir', type=str, default='strategy_comparison_results')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    exit(main(args))
