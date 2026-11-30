#!/usr/bin/env python3
"""
LSTM-Attention 两阶段训练脚本

使用方法:
    python train_lstm_attention.py
    
    # 自定义配置
    python train_lstm_attention.py --hidden_dim 256 --pretrain_epochs 150

训练策略:
1. 第一阶段: 在TimeGAN伪时间序列上预训练（学习时序模式）
2. 第二阶段: 在真实数据上微调标定（校准输出分布）
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

# 添加项目路径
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


def main(args):
    print("=" * 80)
    print("LSTM-Attention Two-Stage Risk Prediction Training")
    print("=" * 80)
    
    # 设置随机种子
    set_seed(args.seed)
    
    # ================================================================
    # 1. 初始化风险计算器
    # ================================================================
    risk_calculator = RiskCalculator(method='nemerow')
    print(f"\nRisk calculation method: {risk_calculator.method}")
    
    # ================================================================
    # 2. 准备预训练数据（TimeGAN伪时间序列）
    # ================================================================
    print("\n" + "-" * 60)
    print("Preparing pretrain data (TimeGAN pseudo time series)...")
    
    pretrain_dataset = TimeGANSequenceDataset(
        csv_path='时间条件GAN_生成数据_V2.csv',
        risk_calculator=risk_calculator,
        seq_length=6,
        target_time='last',
        normalize=args.normalize,
        random_seed=args.seed
    )
    
    # 划分训练/验证集
    indices = list(range(len(pretrain_dataset)))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=args.seed
    )
    
    pretrain_train = Subset(pretrain_dataset, train_idx)
    pretrain_val = Subset(pretrain_dataset, val_idx)
    
    print(f"  Pretrain train set: {len(pretrain_train)} samples")
    print(f"  Pretrain val set: {len(pretrain_val)} samples")
    print(f"  Sequence length: 6")
    print(f"  Feature dim: {pretrain_dataset.get_feature_dim()}")
    
    # ================================================================
    # 3. 准备微调数据（真实观测数据）
    # ================================================================
    print("\n" + "-" * 60)
    print("Preparing finetune data (real observations)...")
    
    finetune_dataset = RealDataSequenceDataset(
        data_2210_path='河流2210.xlsx',
        data_2306_path='河流2306.xlsx',
        risk_calculator=risk_calculator,
        pair_strategy=args.pair_strategy,
        augment_to_length=6 if args.augment_real else None,
        normalize=args.normalize,
        random_seed=args.seed
    )
    
    # 划分训练/验证集
    indices = list(range(len(finetune_dataset)))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=args.seed
    )
    
    finetune_train = Subset(finetune_dataset, train_idx)
    finetune_val = Subset(finetune_dataset, val_idx)
    
    print(f"  Finetune train set: {len(finetune_train)} samples")
    print(f"  Finetune val set: {len(finetune_val)} samples")
    print(f"  Sequence length: {finetune_dataset.get_seq_length()}")
    
    # ================================================================
    # 4. 创建模型
    # ================================================================
    print("\n" + "-" * 60)
    print("Creating model...")
    
    # 确定输入维度
    input_dim = pretrain_dataset.get_feature_dim()  # 14 (13 metals + 1 time)
    
    model = LSTMAttentionModel(
        input_dim=input_dim,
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
    
    print(model)
    print(f"\n  Total parameters: {model.count_parameters():,}")
    
    # ================================================================
    # 5. 创建训练器
    # ================================================================
    trainer = TwoStageTrainer(
        model=model,
        task_type=args.task_type,
        output_dir=args.output_dir
    )
    
    # ================================================================
    # 6. 第一阶段: 预训练
    # ================================================================
    if not args.skip_pretrain:
        pretrain_loss = trainer.pretrain(
            train_dataset=pretrain_train,
            val_dataset=pretrain_val,
            epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            lr=args.pretrain_lr,
            patience=args.patience
        )
    else:
        print("\n  Skipping pretrain stage (--skip_pretrain)")
        pretrain_loss = None
    
    # ================================================================
    # 7. 第二阶段: 微调
    # ================================================================
    if not args.skip_finetune:
        finetune_loss = trainer.finetune(
            train_dataset=finetune_train,
            val_dataset=finetune_val,
            epochs=args.finetune_epochs,
            batch_size=max(8, args.batch_size // 2),  # 较小batch
            lr=args.finetune_lr,
            patience=args.patience,
            freeze_lstm_layers=args.freeze_layers
        )
    else:
        print("\n  Skipping finetune stage (--skip_finetune)")
        finetune_loss = None
    
    # ================================================================
    # 8. 评估（使用验证集）
    # ================================================================
    print("\n" + "-" * 60)
    print("Final Evaluation...")
    
    if len(finetune_val) > 0:
        eval_metrics = trainer.evaluate(finetune_val)
        print("\nValidation Metrics:")
        for name, value in eval_metrics.items():
            print(f"  {name}: {value:.4f}")
    
    # ================================================================
    # 9. 完成
    # ================================================================
    print("\n" + "=" * 80)
    print("Two-Stage Training Complete!")
    print("=" * 80)
    
    print(f"\nOutput files:")
    print(f"  - {args.output_dir}/pretrained_model.pth  (pretrained model)")
    print(f"  - {args.output_dir}/finetuned_model.pth   (finetuned model)")
    print(f"  - {args.output_dir}/training_log.json    (training history)")
    
    print(f"\nFinal Results:")
    if pretrain_loss is not None:
        print(f"  Pretrain val loss: {pretrain_loss:.4f}")
    if finetune_loss is not None:
        print(f"  Finetune val loss: {finetune_loss:.4f}")
    
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='LSTM-Attention Two-Stage Training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # 数据参数
    data_group = parser.add_argument_group('Data Options')
    data_group.add_argument('--augment_real', action='store_true', 
                           help='Augment real data sequences to length 6')
    data_group.add_argument('--pair_strategy', type=str, default='random',
                           choices=['random', 'nearest', 'sequential'],
                           help='Strategy for pairing 2210 and 2306 samples')
    data_group.add_argument('--normalize', action='store_true',
                           help='Normalize input features')
    
    # 模型参数
    model_group = parser.add_argument_group('Model Options')
    model_group.add_argument('--hidden_dim', type=int, default=128,
                            help='LSTM hidden dimension')
    model_group.add_argument('--num_layers', type=int, default=2,
                            help='Number of LSTM layers')
    model_group.add_argument('--attention_dim', type=int, default=64,
                            help='Attention layer dimension')
    model_group.add_argument('--dropout', type=float, default=0.3,
                            help='Dropout rate')
    model_group.add_argument('--bidirectional', action='store_true', default=True,
                            help='Use bidirectional LSTM')
    model_group.add_argument('--attention_type', type=str, default='self',
                            choices=['self', 'additive', 'scaled_dot'],
                            help='Attention mechanism type')
    model_group.add_argument('--task_type', type=str, default='regression',
                            choices=['regression', 'classification'],
                            help='Task type')
    
    # 训练参数
    train_group = parser.add_argument_group('Training Options')
    train_group.add_argument('--pretrain_epochs', type=int, default=100,
                            help='Pretrain epochs')
    train_group.add_argument('--finetune_epochs', type=int, default=50,
                            help='Finetune epochs')
    train_group.add_argument('--batch_size', type=int, default=32,
                            help='Batch size')
    train_group.add_argument('--pretrain_lr', type=float, default=1e-3,
                            help='Pretrain learning rate')
    train_group.add_argument('--finetune_lr', type=float, default=1e-4,
                            help='Finetune learning rate')
    train_group.add_argument('--patience', type=int, default=10,
                            help='Early stopping patience')
    train_group.add_argument('--freeze_layers', type=int, default=0,
                            help='Number of LSTM layers to freeze during finetuning')
    
    # 控制参数
    control_group = parser.add_argument_group('Control Options')
    control_group.add_argument('--skip_pretrain', action='store_true',
                              help='Skip pretrain stage (for comparison)')
    control_group.add_argument('--skip_finetune', action='store_true',
                              help='Skip finetune stage (for comparison)')
    
    # 其他
    parser.add_argument('--output_dir', type=str, default='lstm_attention_results',
                       help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    exit(main(args))
