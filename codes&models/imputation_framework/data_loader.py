"""
数据加载和预处理模块

功能：
- 加载两个时期的重金属数据（2210和2306）
- 合并数据并添加时间特征
- 检查原始缺失情况
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict


class ImputationDataset:
    """缺失值插补数据集管理类"""
    
    def __init__(
        self, 
        data_2210_path: str, 
        data_2306_path: str,
        verbose: bool = True
    ):
        """
        初始化数据集
        
        Args:
            data_2210_path: 2210期数据文件路径（Excel）
            data_2306_path: 2306期数据文件路径（Excel）
            verbose: 是否打印详细信息
        """
        self.verbose = verbose
        self.data_2210_path = Path(data_2210_path)
        self.data_2306_path = Path(data_2306_path)
        
        # 加载数据
        self._load_data()
        
        # 识别重金属列
        self._identify_metal_columns()
        
        if self.verbose:
            self._print_data_info()
    
    def _load_data(self):
        """加载并合并两期数据"""
        # 读取Excel文件
        df_2210 = pd.read_excel(self.data_2210_path)
        df_2306 = pd.read_excel(self.data_2306_path)
        
        # 添加时间标识
        df_2210['pseudo_time'] = 0.0
        df_2306['pseudo_time'] = 1.0
        
        # 添加数据源标识（便于追踪）
        df_2210['source'] = '2210'
        df_2306['source'] = '2306'
        
        # 合并数据
        self.data = pd.concat([df_2210, df_2306], ignore_index=True)
        
        self.n_2210 = len(df_2210)
        self.n_2306 = len(df_2306)
        self.n_total = len(self.data)
    
    def _identify_metal_columns(self):
        """识别重金属特征列"""
        # 排除非重金属列
        exclude_cols = ['pseudo_time', 'source']
        
        # 可能的样本ID列名
        id_patterns = ['id', 'ID', '编号', 'sample', 'Sample', 'site', 'Site', '站点']
        
        all_cols = self.data.columns.tolist()
        
        # 排除ID列和特殊列
        self._metal_columns = []
        for col in all_cols:
            if col in exclude_cols:
                continue
            # 检查是否为ID列
            if any(pattern in col for pattern in id_patterns):
                continue
            # 检查是否为数值类型
            if pd.api.types.is_numeric_dtype(self.data[col]):
                self._metal_columns.append(col)
        
        # 存储列数
        self.n_features = len(self._metal_columns)
    
    def _print_data_info(self):
        """打印数据集信息"""
        print("=" * 60)
        print("📊 数据集信息")
        print("=" * 60)
        print(f"✓ 样本总数: {self.n_total}")
        print(f"  - 2210期: {self.n_2210} 样本")
        print(f"  - 2306期: {self.n_2306} 样本")
        print(f"✓ 重金属特征数: {self.n_features}")
        print(f"  {', '.join(self._metal_columns)}")
        print("=" * 60)
    
    @property
    def metal_columns(self) -> List[str]:
        """返回重金属列名列表"""
        return self._metal_columns
    
    @property
    def time_column(self) -> str:
        """返回时间列名"""
        return 'pseudo_time'
    
    def get_metal_data(self) -> np.ndarray:
        """
        获取重金属数据矩阵（不含时间列）
        
        Returns:
            shape=(n_samples, n_features)的numpy数组
        """
        return self.data[self._metal_columns].values
    
    def get_full_data(self) -> pd.DataFrame:
        """
        获取完整数据（包含时间列和源标识）
        
        Returns:
            完整DataFrame
        """
        return self.data.copy()
    
    def check_original_missing(self) -> Dict:
        """
        检查并报告原始数据的缺失情况
        
        Returns:
            包含缺失统计信息的字典
        """
        metal_data = self.get_metal_data()
        
        missing_info = {
            'total_values': metal_data.size,
            'total_missing': np.isnan(metal_data).sum(),
            'missing_rate': np.isnan(metal_data).sum() / metal_data.size,
            'by_column': {}
        }
        
        for i, col in enumerate(self._metal_columns):
            col_data = metal_data[:, i]
            n_missing = np.isnan(col_data).sum()
            missing_info['by_column'][col] = {
                'count': int(n_missing),
                'rate': float(n_missing / len(col_data))
            }
        
        if self.verbose:
            self._print_missing_info(missing_info)
        
        return missing_info
    
    def _print_missing_info(self, missing_info: Dict):
        """打印缺失信息"""
        print("\n" + "=" * 60)
        print("🔍 原始数据缺失情况")
        print("=" * 60)
        print(f"总值数: {missing_info['total_values']}")
        print(f"缺失值数: {missing_info['total_missing']}")
        print(f"总缺失率: {missing_info['missing_rate']:.2%}")
        print("\n各元素缺失情况:")
        print("-" * 60)
        
        for col, info in missing_info['by_column'].items():
            status = "✓" if info['count'] == 0 else "⚠"
            print(f"  {status} {col:8s}: {info['count']:4d} 缺失 ({info['rate']:.2%})")
        
        print("=" * 60)
    
    def get_statistics(self) -> pd.DataFrame:
        """
        获取各元素的统计信息
        
        Returns:
            包含均值、标准差、分位数等的DataFrame
        """
        metal_data = self.get_metal_data()
        
        stats_list = []
        for i, col in enumerate(self._metal_columns):
            col_data = metal_data[:, i]
            valid_data = col_data[~np.isnan(col_data)]
            
            if len(valid_data) > 0:
                stats_list.append({
                    'element': col,
                    'count': len(valid_data),
                    'mean': np.mean(valid_data),
                    'std': np.std(valid_data),
                    'min': np.min(valid_data),
                    'q25': np.percentile(valid_data, 25),
                    'median': np.median(valid_data),
                    'q75': np.percentile(valid_data, 75),
                    'max': np.max(valid_data)
                })
        
        return pd.DataFrame(stats_list)
