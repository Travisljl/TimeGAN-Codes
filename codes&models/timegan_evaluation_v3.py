
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, wasserstein_distance, probplot, gaussian_kde
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 科研出版标准图表样式
FIGURE_STYLE = {
    'font.family': 'Arial',
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'axes.linewidth': 1.5,
    'grid.linewidth': 0.8,
    'lines.linewidth': 1.5,
    'patch.linewidth': 1.0,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'axes.unicode_minus': False,
    'figure.dpi': 100,
    'savefig.dpi': 300
}

# 色盲友好配色方案
COLORBLIND_COLORS = {
    'real': '#0173B2',      # 蓝色
    'generated': '#DE8F05',  # 橙色
    'v1': '#029E73',        # 绿色
    'v2': '#CC78BC',        # 紫色
    'boundary': '#CA9161',  # 棕色
    'highlight': '#D55E00'  # 红橙色
}

# V3样式配置 - 解决标签重叠问题
PLOT_STYLE_V3 = {
    'title_fontsize': 10,
    'title_pad': 10,          # 标题与图的间距
    'label_fontsize': 9,
    'label_pad': 8,           # 轴标签与刻度的间距
    'tick_labelsize': 8,
    'legend_fontsize': 8,
    'tight_layout_pad': {
        'h_pad': 3.0,         # 垂直间距
        'w_pad': 2.5          # 水平间距
    }
}

plt.rcParams.update(FIGURE_STYLE)

def apply_clean_style(ax, xlabel, ylabel, title):
    """
    V3新增：应用统一的清晰样式，避免标签重叠
    
    Args:
        ax: matplotlib轴对象
        xlabel: x轴标签
        ylabel: y轴标签
        title: 图表标题
    """
    ax.set_xlabel(xlabel, fontsize=PLOT_STYLE_V3['label_fontsize'], 
                  labelpad=PLOT_STYLE_V3['label_pad'])
    ax.set_ylabel(ylabel, fontsize=PLOT_STYLE_V3['label_fontsize'], 
                  labelpad=PLOT_STYLE_V3['label_pad'])
    ax.set_title(title, fontsize=PLOT_STYLE_V3['title_fontsize'], 
                 fontweight='bold', pad=PLOT_STYLE_V3['title_pad'])
    ax.tick_params(axis='both', labelsize=PLOT_STYLE_V3['tick_labelsize'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


class TimeGANEvaluatorV3:
    """时间条件GAN评估器 V3 - 全元素显示 + 清晰样式"""
    
    def __init__(self, real_data_paths, generated_data_path, 
                 v1_data_path=None, output_dir="evaluation_results_v3",
                 figure_format='both'):
        """
        初始化评估器
        Args:
            real_data_paths: 真实数据路径字典 {'2210': path1, '2306': path2}
            generated_data_path: V2生成数据路径
            v1_data_path: V1生成数据路径（可选，用于对比）
            output_dir: 输出目录
            figure_format: 图表格式 'png', 'pdf', 'both'
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 创建子目录
        self.fig_dir = self.output_dir / 'figures'
        self.data_dir = self.output_dir / 'data'
        self.fig_dir.mkdir(exist_ok=True)
        self.data_dir.mkdir(exist_ok=True)
        
        self.figure_format = figure_format
        
        # 加载数据
        print("📥 加载数据...")
        self.real_2210 = pd.read_excel(real_data_paths['2210'])
        self.real_2306 = pd.read_excel(real_data_paths['2306'])
        self.generated_v3 = pd.read_csv(generated_data_path)
        
        # 加载V1数据（如果提供）
        self.has_v1 = v1_data_path is not None and Path(v1_data_path).exists()
        if self.has_v1:
            self.generated_v1 = pd.read_csv(v1_data_path)
            print("✅ V1数据已加载，将进行对比分析")
        
        # 重金属元素列
        self.metal_columns = ['Al', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'As', 'Cd', 'Hg', 'Pb']
        self.metal_columns = [col for col in self.metal_columns if col in self.real_2210.columns]
        
        # 难拟合元素
        self.difficult_elements = ['Hg', 'As', 'Cd']
        
        print(f"✅ 评估器初始化完成")
        print(f"📊 真实数据: 2210({len(self.real_2210)}), 2306({len(self.real_2306)})")
        print(f"🎯 V2生成数据: {len(self.generated_v3)}样本")
        print(f"🧪 评估元素: {len(self.metal_columns)}种")
    
    def generate_all_figures(self):
        """一键生成所有科研图表"""
        print("\n" + "="*60)
        print("🎨 开始生成科研级评估图表")
        print("="*60)
        
        # 图1: 分布拟合质量
        print("\n[1/8] 生成分布拟合质量图...")
        self.plot_distribution_fitting_quality()
        
        # 图2: 时间演化轨迹
        print("[2/8] 生成时间演化轨迹图...")
        self.plot_temporal_evolution_trajectories()
        
        # 图3: V1 vs V2对比（如果有V1数据）
        if self.has_v1:
            print("[3/8] 生成V1 vs V2对比图...")
            self.plot_v1_vs_v2_comparison()
        else:
            print("[3/8] 跳过V1 vs V2对比（未提供V1数据）")
        
        # 图4: 边界点评估
        print("[4/8] 生成边界点拟合评估图...")
        self.plot_boundary_assessment()
        
        # 图5: 相关性矩阵
        print("[5/8] 生成元素相关性矩阵对比...")
        self.plot_correlation_comparison()
        
        # 图6: 难拟合元素分析
        print("[6/9] 生成难拟合元素专项分析...")
        self.plot_difficult_elements_analysis()
        
        # 图6B: 尾部拟合分析（新增）
        print("[6B/9] 生成尾部拟合专项分析...")
        self.plot_tail_fitting_analysis()
        
        # 图7: 物理约束验证
        print("[7/9] 生成物理约束验证图...")
        self.plot_physics_validation()
        
        # 图8: 统计检验汇总
        print("[8/10] 生成统计检验汇总图...")
        self.plot_statistical_summary()
        
        # 图9: 矩匹配分析（V3新增）
        print("[9/10] 生成矩匹配专项分析...")
        self.plot_moment_matching_analysis()
        
        # 生成README
        self._generate_readme()
        
        print("\n" + "="*60)
        print(f"✅ 所有图表已生成完毕（共10张）！")
        print(f"📁 图表位置: {self.fig_dir}")
        print(f"📊 数据位置: {self.data_dir}")
        print("="*60)
    
    def plot_distribution_fitting_quality(self):
        """图1: 分布拟合质量图（核密度估计 + Q-Q图）- V3全元素显示"""
        # 合并真实数据
        real_combined = pd.concat([
            self.real_2210[self.metal_columns],
            self.real_2306[self.metal_columns]
        ], ignore_index=True)
        
        # V3改进：显示全部13个元素（不再筛选）
        selected_elements = self.metal_columns
        n_elements = len(selected_elements)
        fig = plt.figure(figsize=(15, n_elements * 2))  # 调整高度适配13元素
        
        ks_results = []
        
        for idx, element in enumerate(selected_elements):
            # 核密度估计图
            ax1 = plt.subplot(n_elements, 2, idx*2 + 1)
            
            real_data = real_combined[element].values
            gen_data = self.generated_v3[element].values
            
            # 核密度估计
            try:
                kde_real = gaussian_kde(real_data)
                kde_gen = gaussian_kde(gen_data)
                
                x_min = min(real_data.min(), gen_data.min())
                x_max = max(real_data.max(), gen_data.max())
                x_range = np.linspace(x_min, x_max, 200)
                
                ax1.plot(x_range, kde_real(x_range), 
                        color=COLORBLIND_COLORS['real'], 
                        label='Real', linewidth=2)
                ax1.plot(x_range, kde_gen(x_range), 
                        color=COLORBLIND_COLORS['generated'], 
                        label='Generated', linewidth=2, linestyle='--')
                ax1.fill_between(x_range, kde_real(x_range), alpha=0.3, 
                                color=COLORBLIND_COLORS['real'])
                ax1.fill_between(x_range, kde_gen(x_range), alpha=0.3, 
                                color=COLORBLIND_COLORS['generated'])
            except:
                # 如果KDE失败，使用直方图
                ax1.hist(real_data, bins=30, alpha=0.5, density=True,
                        color=COLORBLIND_COLORS['real'], label='Real')
                ax1.hist(gen_data, bins=30, alpha=0.5, density=True,
                        color=COLORBLIND_COLORS['generated'], label='Generated')
            
            # KS检验
            ks_stat, ks_p = ks_2samp(real_data, gen_data)
            ks_results.append({
                'element': element,
                'ks_statistic': ks_stat,
                'ks_p_value': ks_p
            })
            
            # 标注统计信息
            ax1.text(0.05, 0.95, f'KS-test p={ks_p:.4f}',
                    transform=ax1.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    fontsize=9)
            
            ax1.set_xlabel(f'{element} Concentration', fontsize=10)
            ax1.set_ylabel('Density', fontsize=10)
            ax1.set_title(f'{element} Distribution', fontsize=11, fontweight='bold')
            ax1.legend(frameon=False)
            ax1.spines['top'].set_visible(False)
            ax1.spines['right'].set_visible(False)
            
            # Q-Q图
            ax2 = plt.subplot(n_elements, 2, idx*2 + 2)
            
            # 计算分位数
            real_sorted = np.sort(real_data)
            gen_sorted = np.sort(gen_data)
            
            # 对齐长度
            min_len = min(len(real_sorted), len(gen_sorted))
            real_q = np.interp(np.linspace(0, 1, min_len), 
                              np.linspace(0, 1, len(real_sorted)), real_sorted)
            gen_q = np.interp(np.linspace(0, 1, min_len), 
                             np.linspace(0, 1, len(gen_sorted)), gen_sorted)
            
            ax2.scatter(real_q, gen_q, alpha=0.5, s=10, 
                       color=COLORBLIND_COLORS['generated'])
            
            # 添加y=x参考线
            lims = [min(real_q.min(), gen_q.min()), 
                   max(real_q.max(), gen_q.max())]
            ax2.plot(lims, lims, 'k--', alpha=0.75, linewidth=2, label='y=x')
            
            ax2.set_xlabel('Real Quantiles', fontsize=10)
            ax2.set_ylabel('Generated Quantiles', fontsize=10)
            ax2.set_title(f'{element} Q-Q Plot', fontsize=11, fontweight='bold')
            ax2.legend(frameon=False)
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            ax2.set_aspect('equal', adjustable='box')
        
        plt.tight_layout()
        self._save_figure(fig, 'fig1_distribution_fitting')
        plt.close()
        
        # 保存KS检验结果
        ks_df = pd.DataFrame(ks_results)
        ks_df.to_csv(self.data_dir / 'ks_test_results.csv', index=False)
        print(f"  ✓ KS检验结果已保存")
    
    def plot_temporal_evolution_trajectories(self):
        """图2: 时间演化轨迹图（均值 + 95%置信区间）"""
        time_points = sorted(self.generated_v3['pseudo_time'].unique())
        
        # 计算每个时间点的统计量
        evolution_stats = {col: {'mean': [], 'std': [], 'ci_lower': [], 'ci_upper': []} 
                          for col in self.metal_columns}
        
        for tp in time_points:
            tp_data = self.generated_v3[self.generated_v3['pseudo_time'] == tp]
            for col in self.metal_columns:
                values = tp_data[col].values
                mean_val = np.mean(values)
                std_val = np.std(values)
                ci = 1.96 * std_val / np.sqrt(len(values))  # 95% CI
                
                evolution_stats[col]['mean'].append(mean_val)
                evolution_stats[col]['std'].append(std_val)
                evolution_stats[col]['ci_lower'].append(mean_val - ci)
                evolution_stats[col]['ci_upper'].append(mean_val + ci)
        
        # 绘制所有元素的演化图（V3: 5x3布局更清晰）
        fig, axes = plt.subplots(5, 3, figsize=(18, 20))
        axes = axes.flatten()
        
        # 真实数据点
        real_t0_mean = self.real_2210[self.metal_columns].mean()
        real_t1_mean = self.real_2306[self.metal_columns].mean()
        
        smoothness_results = []
        
        for idx, col in enumerate(self.metal_columns):
            if idx < len(axes):
                ax = axes[idx]
                
                means = evolution_stats[col]['mean']
                ci_lower = evolution_stats[col]['ci_lower']
                ci_upper = evolution_stats[col]['ci_upper']
                
                # 绘制均值曲线和置信区间
                ax.plot(time_points, means, '-o', 
                       color=COLORBLIND_COLORS['generated'],
                       linewidth=2, markersize=5, label='Generated Mean')
                ax.fill_between(time_points, ci_lower, ci_upper, 
                               alpha=0.3, color=COLORBLIND_COLORS['generated'],
                               label='95% CI')
                
                # 叠加真实数据点
                ax.plot(0.0, real_t0_mean[col], 's', 
                       color=COLORBLIND_COLORS['real'], 
                       markersize=10, label='Real (t=0)', zorder=5)
                ax.plot(1.0, real_t1_mean[col], 's', 
                       color=COLORBLIND_COLORS['real'], 
                       markersize=10, label='Real (t=1)', zorder=5)
                
                # 计算平滑度（二阶导数）
                if len(means) > 2:
                    second_deriv = np.diff(np.diff(means))
                    smoothness_score = np.std(second_deriv)
                    smoothness_results.append({
                        'element': col,
                        'smoothness_score': smoothness_score
                    })
                    
                    # 标注平滑度
                    ax.text(0.95, 0.05, f'Smoothness: {smoothness_score:.2f}',
                           transform=ax.transAxes, ha='right', va='bottom',
                           fontsize=8, bbox=dict(boxstyle='round', 
                           facecolor='white', alpha=0.7))
                
                # V3: 应用清晰样式
                apply_clean_style(ax, 'Pseudo Time', f'{col} (μg/L)', f'{col}')
                ax.legend(frameon=False, fontsize=PLOT_STYLE_V3['legend_fontsize'], loc='best')
        
        # 隐藏多余子图
        for idx in range(len(self.metal_columns), len(axes)):
            axes[idx].set_visible(False)
        
        # V3: 增加间距避免重叠
        plt.tight_layout(**PLOT_STYLE_V3['tight_layout_pad'])
        self._save_figure(fig, 'fig2_temporal_evolution_all_elements')
        plt.close()
        
        # 保存平滑度结果
        if smoothness_results:
            smoothness_df = pd.DataFrame(smoothness_results)
            smoothness_df.to_csv(self.data_dir / 'smoothness_scores.csv', index=False)
            print(f"  ✓ 平滑度分数已保存")
    
    def plot_v1_vs_v2_comparison(self):
        """图3: V1 vs V2改进对比"""
        if not self.has_v1:
            return
        
        # 合并真实数据
        real_combined = pd.concat([
            self.real_2210[self.metal_columns],
            self.real_2306[self.metal_columns]
        ], ignore_index=True)
        
        # 计算各种指标
        comparison_results = []
        
        for col in self.metal_columns:
            real_data = real_combined[col].values
            v1_data = self.generated_v1[col].values
            v2_data = self.generated_v3[col].values
            
            # KS检验
            _, v1_ks_p = ks_2samp(real_data, v1_data)
            _, v2_ks_p = ks_2samp(real_data, v2_data)
            
            # Wasserstein距离
            v1_ws = wasserstein_distance(real_data, v1_data)
            v2_ws = wasserstein_distance(real_data, v2_data)
            
            # 异常值比例
            v1_q1, v1_q3 = np.percentile(v1_data, [25, 75])
            v1_iqr = v1_q3 - v1_q1
            v1_outliers = np.sum((v1_data < v1_q1 - 1.5*v1_iqr) | 
                                (v1_data > v1_q3 + 1.5*v1_iqr)) / len(v1_data)
            
            v2_q1, v2_q3 = np.percentile(v2_data, [25, 75])
            v2_iqr = v2_q3 - v2_q1
            v2_outliers = np.sum((v2_data < v2_q1 - 1.5*v2_iqr) | 
                                (v2_data > v2_q3 + 1.5*v2_iqr)) / len(v2_data)
            
            comparison_results.append({
                'element': col,
                'v1_ks_p': v1_ks_p,
                'v2_ks_p': v2_ks_p,
                'v1_wasserstein': v1_ws,
                'v2_wasserstein': v2_ws,
                'v1_outlier_ratio': v1_outliers,
                'v2_outlier_ratio': v2_outliers
            })
        
        comparison_df = pd.DataFrame(comparison_results)
        
        # 创建4个子图的对比
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 子图1: KS p-value对比
        ax1 = axes[0, 0]
        x = np.arange(len(self.metal_columns))
        width = 0.35
        ax1.bar(x - width/2, comparison_df['v1_ks_p'], width, 
               label='V1', color=COLORBLIND_COLORS['v1'], alpha=0.8)
        ax1.bar(x + width/2, comparison_df['v2_ks_p'], width, 
               label='V2', color=COLORBLIND_COLORS['v2'], alpha=0.8)
        ax1.axhline(y=0.05, color='red', linestyle='--', linewidth=1.5, 
                   label='Significance (p=0.05)')
        ax1.set_xlabel('Element', fontsize=10)
        ax1.set_ylabel('KS Test p-value', fontsize=10)
        ax1.set_title('Distribution Similarity (Higher is Better)', fontsize=11, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(self.metal_columns, rotation=45, ha='right')
        ax1.legend(frameon=False)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # 子图2: Wasserstein距离对比
        ax2 = axes[0, 1]
        ax2.bar(x - width/2, comparison_df['v1_wasserstein'], width, 
               label='V1', color=COLORBLIND_COLORS['v1'], alpha=0.8)
        ax2.bar(x + width/2, comparison_df['v2_wasserstein'], width, 
               label='V2', color=COLORBLIND_COLORS['v2'], alpha=0.8)
        ax2.set_xlabel('Element', fontsize=10)
        ax2.set_ylabel('Wasserstein Distance', fontsize=10)
        ax2.set_title('Distribution Distance (Lower is Better)', fontsize=11, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(self.metal_columns, rotation=45, ha='right')
        ax2.legend(frameon=False)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # 子图3: 异常值比例对比
        ax3 = axes[1, 0]
        ax3.bar(x - width/2, comparison_df['v1_outlier_ratio']*100, width, 
               label='V1', color=COLORBLIND_COLORS['v1'], alpha=0.8)
        ax3.bar(x + width/2, comparison_df['v2_outlier_ratio']*100, width, 
               label='V2', color=COLORBLIND_COLORS['v2'], alpha=0.8)
        ax3.set_xlabel('Element', fontsize=10)
        ax3.set_ylabel('Outlier Ratio (%)', fontsize=10)
        ax3.set_title('Outlier Percentage (Lower is Better)', fontsize=11, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(self.metal_columns, rotation=45, ha='right')
        ax3.legend(frameon=False)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        
        # 子图4: 改进度雷达图
        ax4 = axes[1, 1]
        
        # 计算改进度（百分比）
        ks_improvement = ((comparison_df['v2_ks_p'] - comparison_df['v1_ks_p']) / 
                         (comparison_df['v1_ks_p'] + 1e-10) * 100).mean()
        ws_improvement = ((comparison_df['v1_wasserstein'] - comparison_df['v2_wasserstein']) / 
                         (comparison_df['v1_wasserstein'] + 1e-10) * 100).mean()
        outlier_improvement = ((comparison_df['v1_outlier_ratio'] - comparison_df['v2_outlier_ratio']) / 
                              (comparison_df['v1_outlier_ratio'] + 1e-10) * 100).mean()
        
        metrics = ['KS p-value\nImprovement', 'Wasserstein\nDistance Reduction', 
                  'Outlier Ratio\nReduction']
        values = [ks_improvement, ws_improvement, outlier_improvement]
        
        colors = [COLORBLIND_COLORS['generated'] if v > 0 else COLORBLIND_COLORS['highlight'] 
                 for v in values]
        bars = ax4.barh(metrics, values, color=colors, alpha=0.8)
        
        # 添加数值标签
        for bar, value in zip(bars, values):
            width = bar.get_width()
            ax4.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{value:.1f}%', ha='left' if width > 0 else 'right', 
                    va='center', fontsize=10, fontweight='bold')
        
        ax4.axvline(x=0, color='black', linewidth=1.5)
        ax4.set_xlabel('Improvement (%)', fontsize=10)
        ax4.set_title('Overall V2 Improvement', fontsize=11, fontweight='bold')
        ax4.spines['top'].set_visible(False)
        ax4.spines['right'].set_visible(False)
        
        plt.tight_layout()
        self._save_figure(fig, 'fig3_v1_vs_v2_comparison')
        plt.close()
        
        # 保存对比结果
        comparison_df.to_csv(self.data_dir / 'v1_vs_v2_comparison.csv', index=False)
        print(f"  ✓ V1 vs V2对比结果已保存")
    
    def plot_boundary_assessment(self):
        """图4: 边界点拟合评估图（t=0和t=1）- V3优化布局"""
        # V3: 改为5x3布局，更清晰
        fig, axes = plt.subplots(5, 3, figsize=(16, 18))
        axes = axes.flatten()
        
        # t=0和t=1的生成数据
        gen_t0 = self.generated_v3[self.generated_v3['pseudo_time'] == 0.0]
        gen_t1 = self.generated_v3[self.generated_v3['pseudo_time'] == 1.0]
        
        boundary_results = []
        
        for idx, col in enumerate(self.metal_columns):
            if idx < len(axes):
                ax = axes[idx]
                
                # 准备数据
                data_to_plot = [
                    self.real_2210[col].values,
                    gen_t0[col].values,
                    self.real_2306[col].values,
                    gen_t1[col].values
                ]
                
                positions = [1, 2, 4, 5]
                colors = [COLORBLIND_COLORS['real'], COLORBLIND_COLORS['generated'],
                         COLORBLIND_COLORS['real'], COLORBLIND_COLORS['generated']]
                
                # 绘制箱线图
                bp = ax.boxplot(data_to_plot, positions=positions, widths=0.6,
                               patch_artist=True, showfliers=True,
                               boxprops=dict(linewidth=1.5),
                               whiskerprops=dict(linewidth=1.5),
                               capprops=dict(linewidth=1.5),
                               medianprops=dict(linewidth=2, color='darkred'))
                
                # 设置颜色
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.6)
                
                # KS检验
                _, ks_p_t0 = ks_2samp(self.real_2210[col].values, gen_t0[col].values)
                _, ks_p_t1 = ks_2samp(self.real_2306[col].values, gen_t1[col].values)
                
                boundary_results.append({
                    'element': col,
                    't0_ks_p_value': ks_p_t0,
                    't1_ks_p_value': ks_p_t1,
                    'both_pass_005': int(ks_p_t0 > 0.05 and ks_p_t1 > 0.05)
                })
                
                # 标注KS检验结果
                ax.text(1.5, ax.get_ylim()[1]*0.95, f'p={ks_p_t0:.3f}',
                       ha='center', fontsize=8,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                ax.text(4.5, ax.get_ylim()[1]*0.95, f'p={ks_p_t1:.3f}',
                       ha='center', fontsize=8,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                
                ax.set_xticks([1.5, 4.5])
                ax.set_xticklabels(['t=0.0\n(2022-10)', 't=1.0\n(2023-06)'], 
                                  fontsize=PLOT_STYLE_V3['tick_labelsize'])
                # V3: 应用清晰样式
                apply_clean_style(ax, '', f'{col} (μg/L)', col)
        
        # 隐藏多余子图
        for idx in range(len(self.metal_columns), len(axes)):
            axes[idx].set_visible(False)
        
        # 添加全局图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=COLORBLIND_COLORS['real'], alpha=0.6, label='Real'),
            Patch(facecolor=COLORBLIND_COLORS['generated'], alpha=0.6, label='Generated')
        ]
        fig.legend(handles=legend_elements, loc='upper center', 
                  bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, 
                  fontsize=PLOT_STYLE_V3['legend_fontsize'])
        
        # V3: 增加间距，给图例留空间
        plt.tight_layout(rect=[0, 0, 1, 0.97], **PLOT_STYLE_V3['tight_layout_pad'])
        self._save_figure(fig, 'fig4_boundary_assessment_all_elements')
        plt.close()
        
        # 保存边界质量结果
        boundary_df = pd.DataFrame(boundary_results)
        boundary_df.to_csv(self.data_dir / 'boundary_quality.csv', index=False)
        
        pass_rate = boundary_df['both_pass_005'].mean() * 100
        print(f"  ✓ 边界点通过率: {pass_rate:.1f}% (p>0.05)")
    
    def plot_correlation_comparison(self):
        """图5: 元素相关性矩阵对比（3联图）"""
        # 合并真实数据
        real_combined = pd.concat([
            self.real_2210[self.metal_columns],
            self.real_2306[self.metal_columns]
        ], ignore_index=True)
        
        # 计算相关性矩阵
        real_corr = real_combined.corr()
        gen_corr = self.generated_v3[self.metal_columns].corr()
        diff_corr = np.abs(real_corr.values - gen_corr.values)
        
        # 创建3联图
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 真实数据相关性
        sns.heatmap(real_corr, annot=True, fmt='.2f', cmap='RdBu_r', 
                   center=0, vmin=-1, vmax=1, ax=axes[0],
                   cbar_kws={'label': 'Correlation'},
                   square=True, linewidths=0.5)
        axes[0].set_title('Real Data Correlation', fontsize=12, fontweight='bold')
        
        # 生成数据相关性
        sns.heatmap(gen_corr, annot=True, fmt='.2f', cmap='RdBu_r', 
                   center=0, vmin=-1, vmax=1, ax=axes[1],
                   cbar_kws={'label': 'Correlation'},
                   square=True, linewidths=0.5)
        axes[1].set_title('Generated Data Correlation', fontsize=12, fontweight='bold')
        
        # 差异热力图
        sns.heatmap(diff_corr, annot=True, fmt='.2f', cmap='YlOrRd', 
                   vmin=0, vmax=0.5, ax=axes[2],
                   cbar_kws={'label': 'Absolute Difference'},
                   square=True, linewidths=0.5,
                   xticklabels=self.metal_columns,
                   yticklabels=self.metal_columns)
        axes[2].set_title('Correlation Difference |Real - Generated|', 
                         fontsize=12, fontweight='bold')
        
        # 计算平均差异
        mask = ~np.eye(diff_corr.shape[0], dtype=bool)
        avg_diff = np.mean(diff_corr[mask])
        preservation = (1 - avg_diff) * 100
        
        fig.text(0.5, 0.02, f'Correlation Preservation: {preservation:.1f}% (Avg Difference: {avg_diff:.3f})',
                ha='center', fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        self._save_figure(fig, 'fig5_correlation_matrices')
        plt.close()
        
        # 保存相关性数据
        corr_data = {
            'avg_difference': avg_diff,
            'preservation_percentage': preservation
        }
        pd.DataFrame([corr_data]).to_csv(self.data_dir / 'correlation_comparison.csv', index=False)
        print(f"  ✓ 相关性保持度: {preservation:.1f}%")
    
    def plot_difficult_elements_analysis(self):
        """图6: 难拟合元素专项分析（Hg, As, Cd）"""
        difficult_elements = [e for e in self.difficult_elements if e in self.metal_columns]
        
        if not difficult_elements:
            print("  ⚠ 未找到难拟合元素，跳过此图")
            return
        
        # 合并真实数据
        real_combined = pd.concat([
            self.real_2210[self.metal_columns],
            self.real_2306[self.metal_columns]
        ], ignore_index=True)
        
        fig, axes = plt.subplots(len(difficult_elements), 3, 
                                figsize=(15, len(difficult_elements)*4))
        
        if len(difficult_elements) == 1:
            axes = axes.reshape(1, -1)
        
        for idx, element in enumerate(difficult_elements):
            real_data = real_combined[element].values
            gen_data = self.generated_v3[element].values
            
            # 子图1: 原始分布对比
            ax1 = axes[idx, 0]
            ax1.hist(real_data, bins=30, alpha=0.6, density=True, 
                    color=COLORBLIND_COLORS['real'], label='Real')
            ax1.hist(gen_data, bins=30, alpha=0.6, density=True, 
                    color=COLORBLIND_COLORS['generated'], label='Generated')
            ax1.set_xlabel(f'{element} Concentration', fontsize=10)
            ax1.set_ylabel('Density', fontsize=10)
            ax1.set_title(f'{element} Distribution', fontsize=11, fontweight='bold')
            ax1.legend(frameon=False)
            ax1.spines['top'].set_visible(False)
            ax1.spines['right'].set_visible(False)
            
            # 子图2: 累积分布函数（CDF）
            ax2 = axes[idx, 1]
            real_sorted = np.sort(real_data)
            gen_sorted = np.sort(gen_data)
            real_cdf = np.arange(1, len(real_sorted)+1) / len(real_sorted)
            gen_cdf = np.arange(1, len(gen_sorted)+1) / len(gen_sorted)
            
            ax2.plot(real_sorted, real_cdf, linewidth=2, 
                    color=COLORBLIND_COLORS['real'], label='Real')
            ax2.plot(gen_sorted, gen_cdf, linewidth=2, linestyle='--',
                    color=COLORBLIND_COLORS['generated'], label='Generated')
            ax2.set_xlabel(f'{element} Concentration', fontsize=10)
            ax2.set_ylabel('Cumulative Probability', fontsize=10)
            ax2.set_title(f'{element} CDF', fontsize=11, fontweight='bold')
            ax2.legend(frameon=False)
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            
            # 子图3: 尾部拟合质量（极值分析）
            ax3 = axes[idx, 2]
            
            # 计算尾部（top 10%和bottom 10%）
            real_p90 = np.percentile(real_data, 90)
            real_p10 = np.percentile(real_data, 10)
            gen_p90 = np.percentile(gen_data, 90)
            gen_p10 = np.percentile(gen_data, 10)
            
            real_upper_tail = real_data[real_data >= real_p90]
            real_lower_tail = real_data[real_data <= real_p10]
            gen_upper_tail = gen_data[gen_data >= gen_p90]
            gen_lower_tail = gen_data[gen_data <= gen_p10]
            
            # 绘制尾部分布
            parts = ax3.violinplot([real_lower_tail, gen_lower_tail, 
                                   real_upper_tail, gen_upper_tail],
                                   positions=[1, 2, 4, 5], widths=0.7,
                                   showmeans=True, showmedians=True)
            
            # 设置颜色
            for i, pc in enumerate(parts['bodies']):
                if i % 2 == 0:
                    pc.set_facecolor(COLORBLIND_COLORS['real'])
                else:
                    pc.set_facecolor(COLORBLIND_COLORS['generated'])
                pc.set_alpha(0.6)
            
            ax3.set_xticks([1.5, 4.5])
            ax3.set_xticklabels(['Lower 10%', 'Upper 10%'])
            ax3.set_ylabel(f'{element} Concentration', fontsize=10)
            ax3.set_title(f'{element} Tail Distribution', fontsize=11, fontweight='bold')
            ax3.spines['top'].set_visible(False)
            ax3.spines['right'].set_visible(False)
            
            # KS检验
            _, ks_p = ks_2samp(real_data, gen_data)
            ax3.text(0.5, 0.95, f'KS p-value: {ks_p:.4f}',
                    transform=ax3.transAxes, ha='center', va='top',
                    fontsize=9, bbox=dict(boxstyle='round', 
                    facecolor='wheat', alpha=0.7))
        
        plt.tight_layout()
        self._save_figure(fig, 'fig6_difficult_elements')
        plt.close()
        print(f"  ✓ 难拟合元素分析完成")
    
    def plot_tail_fitting_analysis(self):
        """图6B: 尾部拟合质量专项分析（P80-P100区间）"""
        real_combined = pd.concat([
            self.real_2210[self.metal_columns],
            self.real_2306[self.metal_columns]
        ], ignore_index=True)
        
        fig, axes = plt.subplots(3, 5, figsize=(20, 12))
        axes = axes.flatten()
        
        tail_results = []
        
        for idx, col in enumerate(self.metal_columns):
            if idx < len(axes):
                ax = axes[idx]
                
                real_data = real_combined[col].values
                gen_data = self.generated_v3[col].values
                
                # 计算分位数
                quantiles = [0.80, 0.90, 0.95, 0.99]
                real_quantiles = np.percentile(real_data, [q*100 for q in quantiles])
                gen_quantiles = np.percentile(gen_data, [q*100 for q in quantiles])
                
                # 绘制P80-P100的放大QQ图
                real_tail = real_data[real_data >= real_quantiles[0]]
                gen_tail = gen_data[gen_data >= gen_quantiles[0]]
                
                real_sorted = np.sort(real_tail)
                gen_sorted = np.sort(gen_tail)
                
                min_len = min(len(real_sorted), len(gen_sorted))
                real_q = np.interp(np.linspace(0, 1, min_len),
                                  np.linspace(0, 1, len(real_sorted)), real_sorted)
                gen_q = np.interp(np.linspace(0, 1, min_len),
                                 np.linspace(0, 1, len(gen_sorted)), gen_sorted)
                
                ax.scatter(real_q, gen_q, alpha=0.5, s=20, 
                          color=COLORBLIND_COLORS['generated'])
                
                # y=x参考线
                lims = [min(real_q.min(), gen_q.min()), 
                       max(real_q.max(), gen_q.max())]
                ax.plot(lims, lims, 'k--', alpha=0.75, linewidth=2)
                
                ax.set_xlabel('Real Quantiles (P80-P100)', fontsize=9)
                ax.set_ylabel('Generated Quantiles (P80-P100)', fontsize=9)
                ax.set_title(f'{col} Tail Q-Q Plot', fontsize=10, fontweight='bold')
                
                # 计算尾部误差
                errors = {}
                for i, q in enumerate(quantiles):
                    rel_error = abs(gen_quantiles[i] - real_quantiles[i]) / (real_quantiles[i] + 1e-8) * 100
                    errors[f'P{int(q*100)}'] = rel_error
                
                # 标注P90/P95误差
                text_str = f"P90: {errors['P90']:.1f}%\nP95: {errors['P95']:.1f}%"
                ax.text(0.05, 0.95, text_str, transform=ax.transAxes,
                       verticalalignment='top', fontsize=8,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                tail_results.append({
                    'element': col,
                    'P80_real': real_quantiles[0],
                    'P90_real': real_quantiles[1],
                    'P95_real': real_quantiles[2],
                    'P99_real': real_quantiles[3],
                    'P80_gen': gen_quantiles[0],
                    'P90_gen': gen_quantiles[1],
                    'P95_gen': gen_quantiles[2],
                    'P99_gen': gen_quantiles[3],
                    'P80_error_pct': errors['P80'],
                    'P90_error_pct': errors['P90'],
                    'P95_error_pct': errors['P95'],
                    'P99_error_pct': errors['P99']
                })
        
        # 隐藏多余子图
        for idx in range(len(self.metal_columns), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        self._save_figure(fig, 'fig6b_tail_fitting_analysis')
        plt.close()
        
        # 保存尾部误差数据
        tail_df = pd.DataFrame(tail_results)
        tail_df.to_csv(self.data_dir / 'tail_quantile_errors.csv', index=False)
        
        avg_p90_error = tail_df['P90_error_pct'].mean()
        avg_p95_error = tail_df['P95_error_pct'].mean()
        print(f"  ✓ 平均P90误差: {avg_p90_error:.1f}%, P95误差: {avg_p95_error:.1f}%")
    
    def plot_physics_validation(self):
        """图7: 物理约束验证图"""
        # 定义合理范围（环境地球化学标准）
        reasonable_ranges = {
            'Al': (0, 50000), 'V': (0, 300), 'Cr': (0, 500), 'Mn': (0, 5000),
            'Fe': (0, 100000), 'Co': (0, 50), 'Ni': (0, 200), 'Cu': (0, 500),
            'Zn': (0, 1000), 'As': (0, 50), 'Cd': (0, 10), 'Hg': (0, 5), 'Pb': (0, 100)
        }
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 子图1: 元素浓度范围检查
        ax1 = axes[0, 0]
        in_range_ratios = []
        
        for col in self.metal_columns:
            if col in reasonable_ranges:
                min_val, max_val = reasonable_ranges[col]
                data = self.generated_v3[col].values
                in_range = np.sum((data >= min_val) & (data <= max_val)) / len(data) * 100
                in_range_ratios.append(in_range)
            else:
                in_range_ratios.append(100)
        
        colors = [COLORBLIND_COLORS['generated'] if r == 100 else COLORBLIND_COLORS['highlight'] 
                 for r in in_range_ratios]
        bars = ax1.barh(self.metal_columns, in_range_ratios, color=colors, alpha=0.8)
        
        ax1.axvline(x=95, color='red', linestyle='--', linewidth=2, label='95% Threshold')
        ax1.set_xlabel('Percentage in Reasonable Range (%)', fontsize=10)
        ax1.set_title('Data Reasonableness Check', fontsize=11, fontweight='bold')
        ax1.legend(frameon=False)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # 子图2: 超标比例饼图
        ax2 = axes[0, 1]
        n_elements = len(self.metal_columns)
        n_pass = sum(1 for r in in_range_ratios if r >= 95)
        n_fail = n_elements - n_pass
        
        colors_pie = [COLORBLIND_COLORS['generated'], COLORBLIND_COLORS['highlight']]
        wedges, texts, autotexts = ax2.pie([n_pass, n_fail], 
                                           labels=['Pass (≥95%)', 'Fail (<95%)'],
                                           autopct='%1.1f%%',
                                           colors=colors_pie, startangle=90,
                                           textprops={'fontsize': 10, 'fontweight': 'bold'})
        ax2.set_title(f'Elements Passing Reasonableness\n({n_pass}/{n_elements})', 
                     fontsize=11, fontweight='bold')
        
        # 子图3: Fe/Al比值关系（典型地球化学比值）
        ax3 = axes[1, 0]
        if 'Fe' in self.metal_columns and 'Al' in self.metal_columns:
            real_combined = pd.concat([self.real_2210, self.real_2306], ignore_index=True)
            
            ax3.scatter(real_combined['Al'], real_combined['Fe'], 
                       alpha=0.6, s=30, color=COLORBLIND_COLORS['real'], 
                       label='Real', edgecolors='black', linewidths=0.5)
            ax3.scatter(self.generated_v3['Al'], self.generated_v3['Fe'], 
                       alpha=0.4, s=20, color=COLORBLIND_COLORS['generated'], 
                       label='Generated')
            
            # 添加典型Fe/Al比值参考线（0.5-0.8）
            al_range = np.linspace(ax3.get_xlim()[0], ax3.get_xlim()[1], 100)
            ax3.plot(al_range, al_range * 0.5, 'r--', linewidth=1.5, alpha=0.7, label='Fe/Al=0.5')
            ax3.plot(al_range, al_range * 0.8, 'r--', linewidth=1.5, alpha=0.7, label='Fe/Al=0.8')
            
            ax3.set_xlabel('Al Concentration', fontsize=10)
            ax3.set_ylabel('Fe Concentration', fontsize=10)
            ax3.set_title('Fe-Al Relationship (Geochemical Ratio)', fontsize=11, fontweight='bold')
            ax3.legend(frameon=False, fontsize=8)
            ax3.spines['top'].set_visible(False)
            ax3.spines['right'].set_visible(False)
        
        # 子图4: 元素浓度统计摘要
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # 计算统计摘要
        total_elements = len(self.metal_columns)
        pass_elements = sum(1 for r in in_range_ratios if r >= 95)
        avg_in_range = np.mean(in_range_ratios)
        
        summary_text = f"""
        Physics Constraint Validation Summary
        ════════════════════════════════════════
        
        Total Elements Evaluated: {total_elements}
        Elements Passing (≥95%): {pass_elements}
        Pass Rate: {pass_elements/total_elements*100:.1f}%
        
        Average In-Range Ratio: {avg_in_range:.1f}%
        
        Elements with 100% Compliance:
        {', '.join([col for col, r in zip(self.metal_columns, in_range_ratios) if r == 100])}
        
        Status: {'✅ PASSED' if pass_elements/total_elements >= 0.9 else '⚠️ NEEDS REVIEW'}
        """
        
        ax4.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        
        plt.tight_layout()
        self._save_figure(fig, 'fig7_physics_validation')
        plt.close()
        
        # 保存物理验证结果
        physics_results = pd.DataFrame({
            'element': self.metal_columns,
            'in_range_percentage': in_range_ratios,
            'pass_threshold_95': [r >= 95 for r in in_range_ratios]
        })
        physics_results.to_csv(self.data_dir / 'physics_validation.csv', index=False)
        print(f"  ✓ 物理约束通过率: {pass_elements}/{total_elements} ({pass_elements/total_elements*100:.1f}%)")
    
    def plot_statistical_summary(self):
        """图8: 统计检验汇总图（森林图风格）"""
        # 合并真实数据
        real_combined = pd.concat([
            self.real_2210[self.metal_columns],
            self.real_2306[self.metal_columns]
        ], ignore_index=True)
        
        # 收集所有统计指标
        stats_results = []
        
        for col in self.metal_columns:
            real_data = real_combined[col].values
            gen_data = self.generated_v3[col].values
            
            # KS检验
            ks_stat, ks_p = ks_2samp(real_data, gen_data)
            
            # Wasserstein距离
            ws_dist = wasserstein_distance(real_data, gen_data)
            
            # 均值和标准差
            real_mean, real_std = np.mean(real_data), np.std(real_data)
            gen_mean, gen_std = np.mean(gen_data), np.std(gen_data)
            
            # 相对误差
            mean_error = abs(gen_mean - real_mean) / real_mean * 100
            std_error = abs(gen_std - real_std) / real_std * 100
            
            stats_results.append({
                'element': col,
                'ks_statistic': ks_stat,
                'ks_p_value': ks_p,
                'wasserstein_distance': ws_dist,
                'mean_error_pct': mean_error,
                'std_error_pct': std_error,
                'significance': '***' if ks_p > 0.05 else ('**' if ks_p > 0.01 else '*')
            })
        
        stats_df = pd.DataFrame(stats_results)
        
        # 创建森林图
        fig, axes = plt.subplots(1, 3, figsize=(18, 8))
        
        # 子图1: KS统计量森林图
        ax1 = axes[0]
        y_pos = np.arange(len(self.metal_columns))
        
        colors = [COLORBLIND_COLORS['generated'] if p > 0.05 else COLORBLIND_COLORS['highlight'] 
                 for p in stats_df['ks_p_value']]
        
        ax1.barh(y_pos, stats_df['ks_statistic'], color=colors, alpha=0.8)
        
        # 添加显著性标记
        for i, (ks_stat, sig) in enumerate(zip(stats_df['ks_statistic'], stats_df['significance'])):
            ax1.text(ks_stat, i, f'  {sig}', va='center', fontsize=10, fontweight='bold')
        
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(self.metal_columns)
        ax1.set_xlabel('KS Statistic', fontsize=10)
        ax1.set_title('KS Test Statistics\n(*** p>0.05, ** p>0.01, * p≤0.01)', 
                     fontsize=11, fontweight='bold')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # 子图2: Wasserstein距离
        ax2 = axes[1]
        ax2.barh(y_pos, stats_df['wasserstein_distance'], 
                color=COLORBLIND_COLORS['generated'], alpha=0.8)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(self.metal_columns)
        ax2.set_xlabel('Wasserstein Distance', fontsize=10)
        ax2.set_title('Distribution Distance\n(Lower is Better)', 
                     fontsize=11, fontweight='bold')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # 子图3: 相对误差
        ax3 = axes[2]
        x_mean = stats_df['mean_error_pct']
        x_std = stats_df['std_error_pct']
        
        ax3.barh(y_pos - 0.2, x_mean, height=0.4, 
                color=COLORBLIND_COLORS['v1'], alpha=0.8, label='Mean Error')
        ax3.barh(y_pos + 0.2, x_std, height=0.4, 
                color=COLORBLIND_COLORS['v2'], alpha=0.8, label='Std Error')
        
        ax3.axvline(x=10, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='10% Threshold')
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(self.metal_columns)
        ax3.set_xlabel('Relative Error (%)', fontsize=10)
        ax3.set_title('Statistical Moment Errors\n(Lower is Better)', 
                     fontsize=11, fontweight='bold')
        ax3.legend(frameon=False, fontsize=9)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        
        plt.tight_layout()
        self._save_figure(fig, 'fig8_statistical_summary')
        plt.close()
        
        # 保存统计汇总
        stats_df.to_csv(self.data_dir / 'statistical_summary.csv', index=False)
        
        # 计算通过率
        pass_rate = (stats_df['ks_p_value'] > 0.05).sum() / len(stats_df) * 100
        print(f"  ✓ KS检验通过率: {pass_rate:.1f}% (p>0.05)")
    
    def plot_moment_matching_analysis(self):
        """图9: 矩匹配分析图（V3新增）"""
        real_combined = pd.concat([
            self.real_2210[self.metal_columns],
            self.real_2306[self.metal_columns]
        ], ignore_index=True)
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # 计算均值和标准差
        moment_results = []
        for col in self.metal_columns:
            real_mean = real_combined[col].mean()
            real_std = real_combined[col].std()
            gen_mean = self.generated_v3[col].mean()
            gen_std = self.generated_v3[col].std()
            
            mean_error = (gen_mean - real_mean) / (real_mean + 1e-8) * 100
            std_error = (gen_std - real_std) / (real_std + 1e-8) * 100
            
            # 分类
            if col in ['Al', 'Fe', 'Mn']:
                category = 'Main'
            elif col in ['Hg', 'As']:
                category = 'Difficult'
            else:
                category = 'Other'
            
            moment_results.append({
                'element': col,
                'category': category,
                'real_mean': real_mean,
                'gen_mean': gen_mean,
                'real_std': real_std,
                'gen_std': gen_std,
                'mean_error_pct': mean_error,
                'std_error_pct': std_error
            })
        
        moment_df = pd.DataFrame(moment_results)
        
        # 子图1: 均值对比（log尺度）
        ax1 = axes[0]
        x = np.arange(len(self.metal_columns))
        width = 0.35
        
        # 分组着色
        colors = ['#E69F00' if c == 'Main' else '#D55E00' if c == 'Difficult' else '#56B4E9' 
                 for c in moment_df['category']]
        
        ax1.bar(x - width/2, moment_df['real_mean'], width, label='Real', 
               alpha=0.8, edgecolor='black', color='#0173B2')
        ax1.bar(x + width/2, moment_df['gen_mean'], width, label='Generated', 
               alpha=0.8, edgecolor='black', color=colors)
        
        ax1.set_xticks(x)
        ax1.set_xticklabels(moment_df['element'], rotation=0, 
                           fontsize=PLOT_STYLE_V3['tick_labelsize'])
        apply_clean_style(ax1, 'Element', 'Mean Concentration (μg/L)', 
                         'Mean Matching: Real vs Generated')
        ax1.legend(frameon=False, fontsize=PLOT_STYLE_V3['legend_fontsize'])
        ax1.set_yscale('log')  # log坐标处理量级差异
        
        # 子图2: 标准差对比（log尺度）
        ax2 = axes[1]
        ax2.bar(x - width/2, moment_df['real_std'], width, label='Real', 
               alpha=0.8, edgecolor='black', color='#0173B2')
        ax2.bar(x + width/2, moment_df['gen_std'], width, label='Generated', 
               alpha=0.8, edgecolor='black', color=colors)
        
        ax2.set_xticks(x)
        ax2.set_xticklabels(moment_df['element'], rotation=0, 
                           fontsize=PLOT_STYLE_V3['tick_labelsize'])
        apply_clean_style(ax2, 'Element', 'Standard Deviation (μg/L)', 
                         'Std Matching: Real vs Generated')
        ax2.legend(frameon=False, fontsize=PLOT_STYLE_V3['legend_fontsize'])
        ax2.set_yscale('log')
        
        plt.tight_layout(**PLOT_STYLE_V3['tight_layout_pad'])
        self._save_figure(fig, 'fig9_moment_matching_analysis')
        plt.close()
        
        # 保存数据
        moment_df.to_csv(self.data_dir / 'moment_matching_results.csv', index=False)
        
        # 打印关键指标
        main_elements = moment_df[moment_df['category'] == 'Main']
        print(f"  ✓ 主控元素均值误差: {main_elements['mean_error_pct'].abs().mean():.1f}%")
        print(f"  ✓ 主控元素标准差误差: {main_elements['std_error_pct'].abs().mean():.1f}%")
    
    def _save_figure(self, fig, filename):
        """保存图表（支持多种格式）"""
        if self.figure_format in ['png', 'both']:
            fig.savefig(self.fig_dir / f'{filename}.png', 
                       dpi=300, bbox_inches='tight')
        if self.figure_format in ['pdf', 'both']:
            fig.savefig(self.fig_dir / f'{filename}.pdf', 
                       bbox_inches='tight')
    
    def _generate_readme(self):
        """生成README文件"""
        readme_content = """# TimeGAN V3 Evaluation Results

## V3改进亮点
- ✅ 显式矩匹配损失 - 优化主控元素Fe/Mn/Al
- ✅ 统一log空间建模 - 改善重尾元素分布
- ✅ 端点样本加权 - 提升边界拟合质量
- ✅ 加权相关性损失 - 强化关键元素对耦合
- ✅ 全元素显示 - 完整展示所有13个元素

## Generated Figures

1. **fig1_distribution_fitting**: Distribution quality with KDE and Q-Q plots (全13元素)
2. **fig2_temporal_evolution_all_elements**: Temporal evolution trajectories (5x3布局，全13元素)
3. **fig3_v1_vs_v2_comparison**: V1 vs V2 improvement comparison (if V1 data available)
4. **fig4_boundary_assessment_all_elements**: Boundary point assessment (5x3布局，全13元素)
5. **fig5_correlation_matrices**: Element correlation matrix comparison
6. **fig6_difficult_elements**: Difficult elements (Hg, As, Cd) analysis
6b. **fig6b_tail_fitting_analysis**: Tail fitting quality (P80-P100)
7. **fig7_physics_validation**: Physics constraint validation
8. **fig8_statistical_summary**: Statistical test summary
9. **fig9_moment_matching_analysis**: Moment matching analysis (V3新增)

## Data Files

- `ks_test_results.csv`: KS test statistics for all elements
- `smoothness_scores.csv`: Temporal smoothness scores
- `v1_vs_v2_comparison.csv`: V1 vs V2 comparison metrics (if available)
- `boundary_quality.csv`: Boundary point quality assessment (**关注端点通过率**)
- `correlation_comparison.csv`: Correlation preservation metrics
- `tail_quantile_errors.csv`: Tail quantile error analysis
- `physics_validation.csv`: Physics constraint validation results
- `statistical_summary.csv`: Comprehensive statistical summary (**关注Fe/Mn/Al误差**)
- `moment_matching_results.csv`: Moment matching results (V3新增，**关键指标**)

## 关键验证指标（V3）

查看以下文件验证V3改进效果：

1. **moment_matching_results.csv**: Fe/Mn/Al的均值和标准差误差
   - 目标：mean_error_pct <8%, std_error_pct <10%
   
2. **boundary_quality.csv**: 端点通过率
   - 目标：overall_pass_rate >50%
   
3. **pairwise_correlation.csv**: Fe-Mn、Fe-Al相关性
   - 目标：abs_difference <0.08-0.10

## Figure Formats

All figures are provided in high-resolution format (300 DPI) suitable for publication.

Generated by TimeGANEvaluatorV3
Date: """ + pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        
        with open(self.output_dir / 'README.txt', 'w', encoding='utf-8') as f:
            f.write(readme_content)


def main():
    """主函数"""
    print("\n" + "="*60)
    print("🚀 TimeGAN V3 科研图表评估系统")
    print("="*60 + "\n")
    print("📋 V3核心改进:")
    print("  ✓ 显式矩匹配损失 - 优化Fe/Mn/Al")
    print("  ✓ 统一log空间建模 - 改善重尾分布")
    print("  ✓ 端点样本加权 - 提升边界质量")
    print("  ✓ 加权相关性 - 强化关键元素对")
    print("  ✓ 全元素显示 - 完整展示13个元素")
    print("="*60)
    
    # 数据路径配置
    real_data_paths = {
        '2210': '河流2210.xlsx',
        '2306': '河流2306.xlsx'
    }
    
    v2_data_path = '时间条件GAN_生成数据_V2.csv'
    v1_data_path = '时间条件GAN_生成数据_优化版.csv'  # 可选
    
    # 检查文件
    missing_files = []
    for name, path in real_data_paths.items():
        if not Path(path).exists():
            missing_files.append(path)
    
    if not Path(v2_data_path).exists():
        missing_files.append(v2_data_path)
    
    if missing_files:
        print(f"❌ 缺少文件: {', '.join(missing_files)}")
        return
    
    # 创建V3评估器
    evaluator = TimeGANEvaluatorV3(
        real_data_paths=real_data_paths,
        generated_data_path=v2_data_path,
        v1_data_path=v1_data_path if Path(v1_data_path).exists() else None,
        output_dir="evaluation_results_v3",
        figure_format='both'  # 同时生成PNG和PDF
    )
    
    # 生成所有图表
    evaluator.generate_all_figures()
    
    print("\n" + "="*60)
    print("✅ V3评估完成！")
    print(f"📁 查看结果: evaluation_results_v3/")
    print(f"📊 关键文件:")
    print(f"   - moment_matching_results.csv (Fe/Mn/Al误差)")
    print(f"   - boundary_quality.csv (端点通过率)")
    print(f"   - statistical_summary.csv (综合统计)")
    print("="*60)
    
    print("\n🎉 评估完成！所有科研图表已生成。")


if __name__ == "__main__":
    main()
