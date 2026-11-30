"""
高级实验管理模块

扩展ImputationExperiment以支持：
- 时间特征集成
- 插补矩阵保存
- 综合对比表生成
"""

import numpy as np
import pandas as pd
from typing import List, Dict
from pathlib import Path

from .experiment import ImputationExperiment
from .evaluator import ImputationResult


class AdvancedImputationExperiment(ImputationExperiment):
    """高级插补实验管理类"""
    
    def __init__(
        self, 
        *args, 
        save_imputed_matrices=True, 
        output_dir='imputation_results_advanced',
        **kwargs
    ):
        """
        初始化高级实验
        
        Args:
            *args: 传递给ImputationExperiment的位置参数
            save_imputed_matrices: 是否保存所有插补后的完整矩阵
            output_dir: 输出目录
            **kwargs: 传递给ImputationExperiment的关键字参数
        """
        super().__init__(*args, **kwargs)
        self.save_imputed_matrices = save_imputed_matrices
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # 存储所有插补矩阵
        self.imputed_matrices = {}  # {method_name: X_imputed}
    
    def run_imputation_with_time(self, imputer, method_name=None):
        """
        运行支持时间特征的插补方法
        
        Args:
            imputer: 插补方法对象
            method_name: 方法名称（如不提供，使用imputer.name）
        
        Returns:
            ImputationResult对象
        """
        if method_name is None:
            method_name = getattr(imputer, 'name', 'Unknown')
        
        if self.verbose:
            print(f"\n🚀 运行插补方法: {method_name}")
            print("-" * 60)
        
        # 获取时间特征
        time_feature = self.dataset.data['pseudo_time'].values[:, None]
        
        # 判断是否为TimeAwareImputer（检查fit方法的参数）
        import inspect
        fit_params = inspect.signature(imputer.fit).parameters
        supports_time = 'time_feature' in fit_params
        
        try:
            if supports_time:
                # 支持时间特征
                imputer.fit(self.X_with_missing, self.masks.observed_mask, time_feature)
                imputed_data = imputer.transform(
                    self.X_with_missing, 
                    self.masks.full_missing_mask, 
                    time_feature
                )
            else:
                # 不支持时间特征
                imputer.fit(self.X_with_missing, self.masks.observed_mask)
                imputed_data = imputer.transform(self.X_with_missing, self.masks.full_missing_mask)
            
            # 保存插补矩阵
            if self.save_imputed_matrices:
                self.imputed_matrices[method_name] = imputed_data.copy()
            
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
            
        except Exception as e:
            print(f"❌ 方法{method_name}执行失败: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def create_comprehensive_table(self) -> pd.DataFrame:
        """
        创建综合对比表
        
        格式:
        - 行: 元素名 + 'Overall'
        - 列: 方法名_指标名 (如 'Linear_time_based_MAE', 'MICE_iter10_MAE', ...)
        
        Returns:
            DataFrame，索引为元素名
        """
        if len(self.results) == 0:
            raise ValueError("No results to compare. Run experiments first.")
        
        # 提取所有元素
        elements = self.dataset.metal_columns + ['Overall']
        
        # 初始化结果字典
        table_data = {'Element': elements}
        
        # 对每个方法和指标
        for result in self.results:
            method_name = result.method_name
            
            for metric in ['MAE', 'MSE', 'RMSE']:
                col_name = f"{method_name}_{metric}"
                values = []
                
                # 各元素值
                for elem in self.dataset.metal_columns:
                    elem_row = result.elementwise_metrics[
                        result.elementwise_metrics['element'] == elem
                    ]
                    if len(elem_row) > 0:
                        values.append(elem_row[metric].values[0])
                    else:
                        values.append(np.nan)
                
                # Overall值
                values.append(result.global_metrics[metric])
                
                table_data[col_name] = values
        
        df = pd.DataFrame(table_data)
        df = df.set_index('Element')
        
        return df
    
    def save_all_results(self):
        """
        保存所有结果，包括：
        1. 综合对比表 (comprehensive_comparison.csv)
        2. 所有插补矩阵 (<method>_imputed_matrix.csv)
        3. 原有格式的结果文件
        """
        print(f"\n💾 保存结果...")
        
        # 1. 保存综合对比表
        comprehensive_table = self.create_comprehensive_table()
        comprehensive_table.to_csv(self.output_dir / 'comprehensive_comparison.csv')
        print(f"  ✓ 综合对比表: comprehensive_comparison.csv")
        
        # 2. 保存所有插补矩阵
        if self.save_imputed_matrices:
            for method_name, X_imputed in self.imputed_matrices.items():
                # 保存为DataFrame
                df_imputed = pd.DataFrame(
                    X_imputed,
                    columns=self.dataset.metal_columns
                )
                df_imputed['pseudo_time'] = self.dataset.data['pseudo_time'].values
                
                # 清理文件名（移除可能的特殊字符）
                safe_name = method_name.replace('/', '_').replace('\\', '_')
                filename = f'{safe_name}_imputed_matrix.csv'
                
                df_imputed.to_csv(self.output_dir / filename, index=False)
            
            print(f"  ✓ 插补矩阵: {len(self.imputed_matrices)}个文件")
        
        # 3. 保存原有格式的结果
        # 调用父类方法保存传统格式
        comparison_table = self.evaluator.compare_methods(self.results)
        comparison_table.to_csv(self.output_dir / 'global_comparison.csv', index=False)
        
        # 保存单元素详细结果
        for result in self.results:
            safe_name = result.method_name.replace('/', '_').replace('\\', '_')
            filename = f"{safe_name}_elementwise.csv"
            result.elementwise_metrics.to_csv(self.output_dir / filename, index=False)
        
        # 保存各元素对比
        for metric in ['MAE', 'MSE', 'RMSE']:
            pivot = self.get_elementwise_comparison(metric)
            pivot.to_csv(self.output_dir / f'elementwise_{metric}.csv')
        
        print(f"  ✓ 传统格式结果: global_comparison.csv, elementwise_*.csv")
        print(f"\n✅ 所有结果已保存至: {self.output_dir}")
