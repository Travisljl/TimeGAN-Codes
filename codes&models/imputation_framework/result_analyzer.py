"""
结果分析和可视化模块

提供结果分析、排名、可视化功能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class ResultAnalyzer:
    """结果分析和可视化类"""
    
    def __init__(self, results_dir='imputation_results_advanced'):
        """
        初始化结果分析器
        
        Args:
            results_dir: 结果目录路径
        """
        self.results_dir = Path(results_dir)
        
        # 加载综合对比表
        comp_file = self.results_dir / 'comprehensive_comparison.csv'
        if not comp_file.exists():
            raise FileNotFoundError(
                f"未找到综合对比表: {comp_file}\n"
                "请先运行实验并保存结果"
            )
        
        self.comprehensive_table = pd.read_csv(comp_file, index_col=0)
        
        # 设置绘图风格
        sns.set_style("whitegrid")
        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def plot_method_comparison(self, metric='MAE', save_path=None, figsize=(12, 6)):
        """
        绘制方法对比柱状图（基于Overall）
        
        Args:
            metric: 对比指标 ('MAE', 'MSE', 'RMSE')
            save_path: 保存路径（None=不保存）
            figsize: 图形大小
        """
        # 提取该指标的所有列
        metric_cols = [col for col in self.comprehensive_table.columns 
                      if col.endswith(f'_{metric}')]
        
        if len(metric_cols) == 0:
            print(f"警告：未找到{metric}相关的列")
            return
        
        # 提取Overall行
        if 'Overall' not in self.comprehensive_table.index:
            print("警告：未找到Overall行")
            return
        
        overall_data = self.comprehensive_table.loc['Overall', metric_cols]
        
        # 方法名（移除_MAE等后缀）
        methods = [col.replace(f'_{metric}', '') for col in metric_cols]
        
        # 绘图
        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.bar(range(len(methods)), overall_data.values, color='steelblue', alpha=0.8)
        
        ax.set_xlabel('Method', fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'Overall {metric} Comparison Across Methods', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right')
        
        # 在柱子上添加数值
        for i, (bar, val) in enumerate(zip(bars, overall_data.values)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}',
                   ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  图表已保存: {save_path}")
        
        plt.show()
    
    def plot_element_heatmap(self, metric='MAE', save_path=None, figsize=(14, 8)):
        """
        绘制元素×方法热力图
        
        Args:
            metric: 对比指标
            save_path: 保存路径
            figsize: 图形大小
        """
        metric_cols = [col for col in self.comprehensive_table.columns 
                      if col.endswith(f'_{metric}')]
        
        if len(metric_cols) == 0:
            print(f"警告：未找到{metric}相关的列")
            return
        
        # 排除Overall行
        data = self.comprehensive_table.drop('Overall', errors='ignore')[metric_cols]
        
        # 重命名列（移除_MAE等后缀）
        data.columns = [col.replace(f'_{metric}', '') for col in data.columns]
        
        # 绘制热力图
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            data, 
            annot=True, 
            fmt='.3f', 
            cmap='YlOrRd',
            cbar_kws={'label': metric},
            ax=ax
        )
        
        ax.set_title(f'{metric} by Element and Method', fontsize=14, fontweight='bold')
        ax.set_xlabel('Method', fontsize=12)
        ax.set_ylabel('Element', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  热力图已保存: {save_path}")
        
        plt.show()
    
    def rank_methods(self, metric='MAE'):
        """
        对方法进行排名（基于Overall）
        
        Args:
            metric: 排名依据的指标
        
        Returns:
            排序后的Series
        """
        metric_cols = [col for col in self.comprehensive_table.columns 
                      if col.endswith(f'_{metric}')]
        
        if 'Overall' not in self.comprehensive_table.index:
            print("警告：未找到Overall行")
            return None
        
        overall_data = self.comprehensive_table.loc['Overall', metric_cols]
        
        # 排序（MAE/MSE/RMSE越小越好）
        ranked = overall_data.sort_values()
        
        print(f"\n🏆 方法排名 (基于Overall {metric}):")
        print("=" * 70)
        for rank, (method_col, value) in enumerate(ranked.items(), 1):
            method = method_col.replace(f'_{metric}', '')
            stars = "⭐" * min(5, 6 - rank)  # 前5名显示星星
            print(f"  {rank}. {method:30s}: {value:8.4f}  {stars}")
        print("=" * 70)
        
        return ranked
    
    def identify_best_per_element(self, metric='MAE'):
        """
        识别每个元素的最佳方法
        
        Args:
            metric: 评估指标
        
        Returns:
            DataFrame，包含每个元素的最佳方法及其值
        """
        metric_cols = [col for col in self.comprehensive_table.columns 
                      if col.endswith(f'_{metric}')]
        
        # 排除Overall
        data = self.comprehensive_table.drop('Overall', errors='ignore')[metric_cols]
        
        print(f"\n🎯 各元素最佳方法 (基于{metric}):")
        print("=" * 70)
        
        best_methods = []
        
        for elem in data.index:
            row = data.loc[elem]
            best_col = row.idxmin()
            best_method = best_col.replace(f'_{metric}', '')
            best_value = row[best_col]
            
            print(f"  {elem:10s}: {best_method:30s} ({metric}={best_value:.4f})")
            
            best_methods.append({
                'Element': elem,
                'Best_Method': best_method,
                f'Best_{metric}': best_value
            })
        
        print("=" * 70)
        
        return pd.DataFrame(best_methods)
    
    def plot_method_comparison_boxplot(self, metric='MAE', save_path=None, figsize=(12, 6)):
        """
        绘制各方法在所有元素上的箱线图
        
        Args:
            metric: 对比指标
            save_path: 保存路径
            figsize: 图形大小
        """
        metric_cols = [col for col in self.comprehensive_table.columns 
                      if col.endswith(f'_{metric}')]
        
        # 排除Overall行
        data = self.comprehensive_table.drop('Overall', errors='ignore')[metric_cols]
        
        # 重命名列
        data.columns = [col.replace(f'_{metric}', '') for col in data.columns]
        
        # 绘制箱线图
        fig, ax = plt.subplots(figsize=figsize)
        data.boxplot(ax=ax, rot=45, patch_artist=True)
        
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'{metric} Distribution Across Elements by Method', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  箱线图已保存: {save_path}")
        
        plt.show()
    
    def generate_summary_report(self, output_file='analysis_summary.txt'):
        """
        生成文本摘要报告
        
        Args:
            output_file: 输出文件名
        """
        output_path = self.results_dir / output_file
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("插补方法对比实验 - 摘要报告\n")
            f.write("=" * 80 + "\n\n")
            
            # 方法列表
            metric_cols = [col for col in self.comprehensive_table.columns if col.endswith('_MAE')]
            methods = [col.replace('_MAE', '') for col in metric_cols]
            f.write(f"对比方法数: {len(methods)}\n")
            f.write(f"方法列表: {', '.join(methods)}\n\n")
            
            # 元素列表
            elements = [idx for idx in self.comprehensive_table.index if idx != 'Overall']
            f.write(f"元素数: {len(elements)}\n")
            f.write(f"元素列表: {', '.join(elements)}\n\n")
            
            # 各指标排名
            for metric in ['MAE', 'MSE', 'RMSE']:
                f.write(f"\n{'='*60}\n")
                f.write(f"{metric} 排名:\n")
                f.write(f"{'='*60}\n")
                
                metric_cols = [col for col in self.comprehensive_table.columns 
                              if col.endswith(f'_{metric}')]
                if 'Overall' in self.comprehensive_table.index:
                    overall_data = self.comprehensive_table.loc['Overall', metric_cols]
                    ranked = overall_data.sort_values()
                    
                    for rank, (method_col, value) in enumerate(ranked.items(), 1):
                        method = method_col.replace(f'_{metric}', '')
                        f.write(f"{rank}. {method:30s}: {value:.4f}\n")
        
        print(f"\n📄 摘要报告已保存: {output_path}")
