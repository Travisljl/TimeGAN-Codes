"""
实验管理模块

功能：
- 整合数据加载、掩码生成、评估等功能
- 提供统一的实验接口
- 支持多方法对比
"""

import numpy as np
import pandas as pd
from typing import List, Dict
from pathlib import Path

from .data_loader import ImputationDataset
from .missing_mask import MaskManager, MaskSet
from .evaluator import ImputationEvaluator, ImputationResult


class ImputationExperiment:
    """插补实验管理类"""
    
    def __init__(
        self,
        data_2210_path: str,
        data_2306_path: str,
        missing_rate: float = 0.2,
        random_seed: int = 42,
        masking_strategy: str = 'random',
        only_on_complete: bool = True,
        verbose: bool = True
    ):
        """
        初始化实验
        
        Args:
            data_2210_path: 2210期数据路径
            data_2306_path: 2306期数据路径
            missing_rate: 人工遮挡比例
            random_seed: 随机种子
            masking_strategy: 遮挡策略 ('random', 'column-wise', 'block')
            only_on_complete: 是否只在完整值上遮挡
            verbose: 是否打印详细信息
        """
        self.missing_rate = missing_rate
        self.random_seed = random_seed
        self.masking_strategy = masking_strategy
        self.only_on_complete = only_on_complete
        self.verbose = verbose
        
        # 加载数据
        self.dataset = ImputationDataset(
            data_2210_path, data_2306_path, verbose=verbose
        )
        
        # 获取原始数据矩阵
        self.X_original = self.dataset.get_metal_data()
        
        # 创建掩码管理器
        self.mask_manager = MaskManager(self.X_original, verbose=verbose)
        
        # 生成人工遮挡掩码
        self.masks = self.mask_manager.create_artificial_missing(
            missing_rate=missing_rate,
            random_seed=random_seed,
            only_on_complete=only_on_complete,
            strategy=masking_strategy
        )
        
        # 创建带人工缺失的数据
        self.X_with_missing = self.mask_manager.apply_mask_to_data(
            self.X_original, self.masks.artificial_mask
        )
        
        # 创建评估器
        self.evaluator = ImputationEvaluator(verbose=verbose)
        
        # 存储结果
        self.results = []
    
    def check_data_quality(self):
        """检查数据质量和实验设置"""
        print("\n" + "=" * 60)
        print("🔬 实验配置检查")
        print("=" * 60)
        
        # 数据集信息
        print(f"\n数据集:")
        print(f"  样本数: {self.dataset.n_total}")
        print(f"  特征数: {self.dataset.n_features}")
        print(f"  元素: {', '.join(self.dataset.metal_columns[:5])}...")
        
        # 缺失情况
        missing_info = self.dataset.check_original_missing()
        print(f"\n原始缺失:")
        print(f"  缺失值数: {missing_info['total_missing']}")
        print(f"  缺失率: {missing_info['missing_rate']:.2%}")
        
        # 人工遮挡
        n_artificial = self.masks.artificial_mask.sum()
        n_evaluation = self.masks.evaluation_mask.sum()
        print(f"\n人工遮挡:")
        print(f"  策略: {self.masking_strategy}")
        print(f"  目标缺失率: {self.missing_rate:.2%}")
        print(f"  遮挡数量: {n_artificial}")
        print(f"  评估位置: {n_evaluation}")
        
        # 数据统计
        print(f"\n数据矩阵:")
        print(f"  X_original: {self.X_original.shape}")
        print(f"  X_with_missing: {self.X_with_missing.shape}")
        print(f"  观测值: {self.masks.observed_mask.sum()}")
        print(f"  总缺失值: {self.masks.full_missing_mask.sum()}")
        
        print("=" * 60)
    
    def run_imputation(
        self,
        imputer,
        method_name: str = None
    ) -> ImputationResult:
        """
        运行单个插补方法
        
        Args:
            imputer: 插补方法对象（需实现fit和transform方法）
            method_name: 方法名称（如不提供，使用imputer.name）
        
        Returns:
            ImputationResult对象
        """
        if method_name is None:
            method_name = getattr(imputer, 'name', 'Unknown')
        
        if self.verbose:
            print(f"\n🚀 运行插补方法: {method_name}")
            print("-" * 60)
        
        # 拟合和转换
        # 注意：某些方法可能需要训练，传入observed_mask
        imputer.fit(self.X_with_missing, self.masks.observed_mask)
        imputed_data = imputer.transform(self.X_with_missing, self.masks.full_missing_mask)
        
        # 评估
        result = self.evaluator.evaluate(
            true_values=self.X_original,
            imputed_values=imputed_data,
            eval_mask=self.masks.evaluation_mask,
            metal_columns=self.dataset.metal_columns,
            method_name=method_name,
            metadata={
                'missing_rate': self.missing_rate,
                'random_seed': self.random_seed,
                'masking_strategy': self.masking_strategy
            }
        )
        
        # 保存结果
        self.results.append(result)
        
        return result
    
    def run_comparison(
        self,
        imputers: List,
        method_names: List[str] = None
    ) -> pd.DataFrame:
        """
        运行多个插补方法并对比
        
        Args:
            imputers: 插补方法对象列表
            method_names: 方法名称列表（可选）
        
        Returns:
            对比表格DataFrame
        """
        if method_names is None:
            method_names = [None] * len(imputers)
        
        # 清空之前的结果
        self.results = []
        
        # 运行所有方法
        for imputer, name in zip(imputers, method_names):
            self.run_imputation(imputer, name)
        
        # 生成对比表
        comparison_table = self.evaluator.compare_methods(self.results)
        
        # 打印对比结果
        if self.verbose:
            print("\n" + "=" * 80)
            print("📊 方法对比结果")
            print("=" * 80)
            print(comparison_table[['method_name', 'MAE', 'MSE', 'RMSE']].to_string(index=False))
            print("=" * 80)
        
        return comparison_table
    
    def get_elementwise_comparison(
        self,
        metric: str = 'MAE'
    ) -> pd.DataFrame:
        """
        获取各元素的方法对比
        
        Args:
            metric: 对比指标（'MAE', 'MSE', 'RMSE'）
        
        Returns:
            pivot表格，行为元素，列为方法
        """
        all_elem_metrics = []
        
        for result in self.results:
            elem_df = result.elementwise_metrics.copy()
            elem_df['method'] = result.method_name
            all_elem_metrics.append(elem_df)
        
        combined = pd.concat(all_elem_metrics, ignore_index=True)
        
        # 创建pivot表
        pivot = combined.pivot(
            index='element',
            columns='method',
            values=metric
        )
        
        return pivot
    
    def save_results(
        self,
        output_dir: str = 'imputation_results'
    ):
        """
        保存实验结果
        
        Args:
            output_dir: 输出目录
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        # 保存全局对比表
        comparison_table = self.evaluator.compare_methods(self.results)
        comparison_table.to_csv(output_path / 'global_comparison.csv', index=False)
        
        # 保存单元素详细结果
        for result in self.results:
            filename = f"{result.method_name}_elementwise.csv"
            result.elementwise_metrics.to_csv(output_path / filename, index=False)
        
        # 保存各元素对比
        for metric in ['MAE', 'MSE', 'RMSE']:
            pivot = self.get_elementwise_comparison(metric)
            pivot.to_csv(output_path / f'elementwise_{metric}.csv')
        
        if self.verbose:
            print(f"\n✓ 结果已保存至: {output_path}")
