"""
插补评估模块

功能：
- 计算插补误差指标（MAE/MSE/RMSE）
- 支持全局和单元素评估
- 结果结构化存储
"""

import numpy as np
import pandas as pd
from typing import List, Dict
from dataclasses import dataclass, asdict


@dataclass
class ImputationResult:
    """插补评估结果数据类"""
    method_name: str
    global_metrics: Dict[str, float]  # 全局指标
    elementwise_metrics: pd.DataFrame  # 单元素指标
    metadata: Dict  # 额外信息（缺失率、种子等）
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        转换为单行DataFrame（用于多方法对比）
        
        Returns:
            包含方法名和全局指标的DataFrame
        """
        row_data = {
            'method_name': self.method_name,
            **self.global_metrics,
            **{f'meta_{k}': v for k, v in self.metadata.items()}
        }
        return pd.DataFrame([row_data])
    
    def summary(self):
        """打印简洁摘要"""
        print("\n" + "=" * 60)
        print(f"📊 插补评估结果: {self.method_name}")
        print("=" * 60)
        print("\n全局指标:")
        for metric, value in self.global_metrics.items():
            print(f"  {metric:12s}: {value:.4f}")
        
        print("\n元数据:")
        for key, value in self.metadata.items():
            print(f"  {key:20s}: {value}")
        
        print("\n单元素指标（前5个）:")
        print(self.elementwise_metrics.head().to_string(index=False))
        print("=" * 60)


class ImputationEvaluator:
    """插补评估器"""
    
    def __init__(self, verbose: bool = True):
        """
        初始化评估器
        
        Args:
            verbose: 是否打印详细信息
        """
        self.verbose = verbose
    
    def evaluate(
        self,
        true_values: np.ndarray,
        imputed_values: np.ndarray,
        eval_mask: np.ndarray,
        metal_columns: List[str],
        method_name: str = "Unknown",
        metadata: Dict = None
    ) -> ImputationResult:
        """
        评估插补结果
        
        Args:
            true_values: 真实值矩阵 (n_samples, n_features)
            imputed_values: 插补值矩阵 (n_samples, n_features)
            eval_mask: 评估掩码 (n_samples, n_features), True=需评估
            metal_columns: 元素列名列表
            method_name: 插补方法名称
            metadata: 额外元数据
        
        Returns:
            ImputationResult对象
        """
        # 验证输入形状
        assert true_values.shape == imputed_values.shape == eval_mask.shape, \
            "Input shapes must match"
        assert len(metal_columns) == true_values.shape[1], \
            "Number of columns must match metal_columns length"
        
        # 计算全局指标
        global_metrics = self.compute_global_metrics(
            true_values, imputed_values, eval_mask
        )
        
        # 计算单元素指标
        elementwise_metrics = self.compute_elementwise_metrics(
            true_values, imputed_values, eval_mask, metal_columns
        )
        
        # 准备元数据
        if metadata is None:
            metadata = {}
        metadata.update({
            'n_samples': true_values.shape[0],
            'n_features': true_values.shape[1],
            'n_evaluated': eval_mask.sum()
        })
        
        result = ImputationResult(
            method_name=method_name,
            global_metrics=global_metrics,
            elementwise_metrics=elementwise_metrics,
            metadata=metadata
        )
        
        if self.verbose:
            result.summary()
        
        return result
    
    def compute_global_metrics(
        self,
        true_values: np.ndarray,
        imputed_values: np.ndarray,
        eval_mask: np.ndarray
    ) -> Dict[str, float]:
        """
        计算全局指标（所有元素宏平均）
        
        Args:
            true_values: 真实值矩阵
            imputed_values: 插补值矩阵
            eval_mask: 评估掩码
        
        Returns:
            包含MAE, MSE, RMSE的字典
        """
        # 只提取需要评估的位置
        true_vals = true_values[eval_mask]
        imp_vals = imputed_values[eval_mask]
        
        # 检查是否有NaN
        if np.isnan(imp_vals).any():
            print("⚠️  警告：插补结果中仍有NaN值，将在计算中忽略")
            valid_idx = ~np.isnan(imp_vals)
            true_vals = true_vals[valid_idx]
            imp_vals = imp_vals[valid_idx]
        
        if len(true_vals) == 0:
            return {'MAE': np.nan, 'MSE': np.nan, 'RMSE': np.nan}
        
        # 计算误差
        errors = imp_vals - true_vals
        abs_errors = np.abs(errors)
        squared_errors = errors ** 2
        
        metrics = {
            'MAE': float(np.mean(abs_errors)),
            'MSE': float(np.mean(squared_errors)),
            'RMSE': float(np.sqrt(np.mean(squared_errors)))
        }
        
        return metrics
    
    def compute_elementwise_metrics(
        self,
        true_values: np.ndarray,
        imputed_values: np.ndarray,
        eval_mask: np.ndarray,
        metal_columns: List[str]
    ) -> pd.DataFrame:
        """
        计算单元素指标
        
        Args:
            true_values: 真实值矩阵
            imputed_values: 插补值矩阵
            eval_mask: 评估掩码
            metal_columns: 元素列名列表
        
        Returns:
            DataFrame，每行一个元素的评估指标
        """
        elem_metrics = []
        
        for j, col in enumerate(metal_columns):
            # 获取该列的评估位置
            mask_col = eval_mask[:, j]
            n_eval = mask_col.sum()
            
            if n_eval == 0:
                # 该元素无评估位置
                elem_metrics.append({
                    'element': col,
                    'MAE': np.nan,
                    'MSE': np.nan,
                    'RMSE': np.nan,
                    'N_eval': 0,
                    'mean_true': np.nan,
                    'mean_imputed': np.nan
                })
                continue
            
            # 提取该列的真实值和插补值
            true_col = true_values[mask_col, j]
            imp_col = imputed_values[mask_col, j]
            
            # 检查NaN
            valid_idx = ~np.isnan(imp_col)
            true_col_valid = true_col[valid_idx]
            imp_col_valid = imp_col[valid_idx]
            
            if len(true_col_valid) == 0:
                elem_metrics.append({
                    'element': col,
                    'MAE': np.nan,
                    'MSE': np.nan,
                    'RMSE': np.nan,
                    'N_eval': n_eval,
                    'mean_true': np.nan,
                    'mean_imputed': np.nan
                })
                continue
            
            # 计算误差
            errors = imp_col_valid - true_col_valid
            abs_errors = np.abs(errors)
            squared_errors = errors ** 2
            
            elem_metrics.append({
                'element': col,
                'MAE': float(np.mean(abs_errors)),
                'MSE': float(np.mean(squared_errors)),
                'RMSE': float(np.sqrt(np.mean(squared_errors))),
                'N_eval': int(n_eval),
                'mean_true': float(np.mean(true_col_valid)),
                'mean_imputed': float(np.mean(imp_col_valid))
            })
        
        return pd.DataFrame(elem_metrics)
    
    def compare_methods(
        self,
        results: List[ImputationResult]
    ) -> pd.DataFrame:
        """
        对比多个插补方法的结果
        
        Args:
            results: ImputationResult对象列表
        
        Returns:
            对比表格DataFrame
        """
        comparison_dfs = [r.to_dataframe() for r in results]
        comparison_table = pd.concat(comparison_dfs, ignore_index=True)
        
        # 排序（按MAE升序）
        if 'MAE' in comparison_table.columns:
            comparison_table = comparison_table.sort_values('MAE')
        
        return comparison_table
