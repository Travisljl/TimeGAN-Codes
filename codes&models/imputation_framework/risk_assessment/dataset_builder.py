"""
风险预测数据集构造器

功能：
1. 整合插补数据和风险指标
2. 统一数据集格式
3. 训练/验证/测试划分（所有方法共用）
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, List, Optional
from pathlib import Path
from sklearn.model_selection import train_test_split

from .risk_calculator import RiskCalculator


class RiskDatasetBuilder:
    """
    风险预测数据集构造器
    
    为每种插补方法生成统一格式的风险数据集，
    所有方法共用同一训练/验证/测试划分
    """
    
    def __init__(
        self,
        imputation_results_dir: str = 'imputation_results_advanced',
        output_dir: str = 'risk_datasets',
        risk_calculator: Optional[RiskCalculator] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        stratify: bool = True,
        random_seed: int = 42
    ):
        """
        初始化数据集构造器
        
        Args:
            imputation_results_dir: 插补结果目录
            output_dir: 输出目录
            risk_calculator: RiskCalculator实例
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            stratify: 是否分层划分（保证各风险等级均衡）
            random_seed: 随机种子
        """
        self.imputation_results_dir = Path(imputation_results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # 风险计算器
        if risk_calculator is None:
            # 使用默认的内梅罗指数
            self.risk_calculator = RiskCalculator(method='nemerow')
        else:
            self.risk_calculator = risk_calculator
        
        # 划分参数
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.stratify = stratify
        self.random_seed = random_seed
        
        # 统一的划分索引（所有方法共用，重要！）
        self.split_indices = None
    
    def build_all_datasets(self) -> Dict:
        """
        为所有插补方法构造风险数据集
        
        Returns:
            dataset_info: 数据集信息字典
        """
        print("\n" + "=" * 80)
        print("🏗️  构造风险预测数据集")
        print("=" * 80)
        
        # 查找所有插补矩阵文件
        imputed_matrix_files = list(self.imputation_results_dir.glob('*_imputed_matrix.csv'))
        
        if len(imputed_matrix_files) == 0:
            raise FileNotFoundError(
                f"未找到插补矩阵文件，请先运行插补实验\n"
                f"目录: {self.imputation_results_dir}\n"
                f"提示: 运行 python run_advanced_comparison.py"
            )
        
        print(f"\n找到 {len(imputed_matrix_files)} 个插补方法的结果")
        
        dataset_info = {}
        
        # 逐个处理每个插补方法
        for i, matrix_file in enumerate(imputed_matrix_files, 1):
            method_name = matrix_file.stem.replace('_imputed_matrix', '')
            
            print(f"\n[{i}/{len(imputed_matrix_files)}] 处理: {method_name}")
            print("-" * 60)
            
            # 构造单个数据集
            dataset = self._build_single_dataset(matrix_file, method_name)
            
            # 保存数据集
            output_file = self.output_dir / f"{method_name}_risk_dataset.csv"
            dataset.to_csv(output_file, index=False)
            
            print(f"  ✓ 保存至: {output_file}")
            
            # 统计信息
            dataset_info[method_name] = {
                'file': str(output_file),
                'n_samples': len(dataset),
                'n_train': int((dataset['split'] == 'train').sum()),
                'n_val': int((dataset['split'] == 'val').sum()),
                'n_test': int((dataset['split'] == 'test').sum()),
                'risk_distribution': dataset['risk_label'].value_counts().to_dict()
            }
        
        # 保存划分索引（所有方法共用）
        self._save_split_indices()
        
        # 保存配置
        self._save_config()
        
        # 打印统计信息
        self._print_summary(dataset_info)
        
        return dataset_info
    
    def _build_single_dataset(self, matrix_file: Path, method_name: str) -> pd.DataFrame:
        """
        构造单个插补方法的风险数据集
        
        Args:
            matrix_file: 插补矩阵文件路径
            method_name: 方法名称
        
        Returns:
            dataset: DataFrame包含以下列
                - sample_id: 样本ID
                - pseudo_time: 时间特征
                - Al, V, Cr, ...: 13个重金属特征
                - risk_score: 风险分数（连续值）
                - risk_label: 风险等级（0/1/2）
                - split: 数据集划分（train/val/test）
        """
        # 1. 加载插补矩阵
        df = pd.read_csv(matrix_file)
        
        # 2. 识别重金属列
        metal_columns = [col for col in df.columns 
                        if col not in ['pseudo_time', 'sample_id', 'source']]
        
        # 添加sample_id（如果没有）
        if 'sample_id' not in df.columns:
            df['sample_id'] = range(len(df))
        
        # 3. 计算风险指标
        metal_data = df[metal_columns].values
        
        print(f"  计算风险指标...")
        risk_scores = self.risk_calculator.calculate_risk(metal_data, metal_columns)
        risk_labels = self.risk_calculator.categorize_risk(risk_scores)
        
        df['risk_score'] = risk_scores
        df['risk_label'] = risk_labels
        
        # 4. 数据集划分（使用统一的索引）
        if self.split_indices is None:
            self._create_split_indices(len(df), risk_labels)
        
        df['split'] = 'train'
        df.loc[self.split_indices['val'], 'split'] = 'val'
        df.loc[self.split_indices['test'], 'split'] = 'test'
        
        # 5. 统计信息
        print(f"  样本数: {len(df)}")
        print(f"  风险分布: 低={int(np.sum(risk_labels==0))}, "
              f"中={int(np.sum(risk_labels==1))}, "
              f"高={int(np.sum(risk_labels==2))}")
        print(f"  风险分数范围: [{risk_scores.min():.3f}, {risk_scores.max():.3f}]")
        
        return df
    
    def _create_split_indices(self, n_samples: int, labels: np.ndarray):
        """
        创建统一的训练/验证/测试划分索引
        
        使用stratified split确保各风险等级在各集合中均衡分布
        
        Args:
            n_samples: 样本总数
            labels: 风险标签数组
        """
        indices = np.arange(n_samples)
        
        if self.stratify and len(np.unique(labels)) > 1:
            # 分层划分
            try:
                # 先划分出测试集
                train_val_idx, test_idx = train_test_split(
                    indices,
                    test_size=self.test_ratio,
                    stratify=labels,
                    random_state=self.random_seed
                )
                
                # 再从训练+验证集中划分验证集
                train_labels = labels[train_val_idx]
                relative_val_ratio = self.val_ratio / (self.train_ratio + self.val_ratio)
                
                train_idx, val_idx = train_test_split(
                    train_val_idx,
                    test_size=relative_val_ratio,
                    stratify=train_labels,
                    random_state=self.random_seed
                )
            except ValueError:
                # 如果某些类别样本太少，退化为简单随机划分
                print("  ⚠️  样本不平衡，使用简单随机划分")
                self.stratify = False
                return self._create_split_indices(n_samples, labels)
        else:
            # 简单随机划分
            train_val_idx, test_idx = train_test_split(
                indices,
                test_size=self.test_ratio,
                random_state=self.random_seed
            )
            
            relative_val_ratio = self.val_ratio / (self.train_ratio + self.val_ratio)
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=relative_val_ratio,
                random_state=self.random_seed
            )
        
        self.split_indices = {
            'train': train_idx.tolist(),
            'val': val_idx.tolist(),
            'test': test_idx.tolist()
        }
        
        print(f"\n  数据集划分:")
        print(f"    训练集: {len(train_idx)} ({len(train_idx)/n_samples:.1%})")
        print(f"    验证集: {len(val_idx)} ({len(val_idx)/n_samples:.1%})")
        print(f"    测试集: {len(test_idx)} ({len(test_idx)/n_samples:.1%})")
    
    def _save_split_indices(self):
        """保存划分索引（重要：确保所有方法使用相同划分）"""
        indices_file = self.output_dir / 'split_indices.json'
        
        with open(indices_file, 'w') as f:
            json.dump(self.split_indices, f, indent=2)
        
        print(f"\n✓ 统一划分索引已保存: {indices_file}")
    
    def _save_config(self):
        """保存风险计算配置"""
        config = {
            'risk_method': self.risk_calculator.method,
            'reference_values': self.risk_calculator.reference_values,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'stratify': self.stratify,
            'random_seed': self.random_seed
        }
        
        config_file = self.output_dir / 'risk_config.json'
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"✓ 风险计算配置已保存: {config_file}")
    
    def _print_summary(self, dataset_info: Dict):
        """打印汇总信息"""
        print("\n" + "=" * 80)
        print("📊 数据集构造完成")
        print("=" * 80)
        
        for method, info in dataset_info.items():
            print(f"\n{method}:")
            print(f"  总样本: {info['n_samples']}")
            print(f"  训练集: {info['n_train']}")
            print(f"  验证集: {info['n_val']}")
            print(f"  测试集: {info['n_test']}")
            
            # 风险分布
            risk_dist = info['risk_distribution']
            risk_labels = ['低风险', '中风险', '高风险']
            print(f"  风险分布: ", end="")
            for label_id in [0, 1, 2]:
                count = risk_dist.get(label_id, 0)
                print(f"{risk_labels[label_id]}={count} ", end="")
            print()
