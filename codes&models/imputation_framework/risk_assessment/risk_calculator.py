"""
重金属风险指标计算器

支持多种风险评价方法：
1. 单因子污染指数 (Single Factor Index)
2. 内梅罗综合污染指数 (Nemerow Index) - 推荐
3. 潜在生态风险指数 (Potential Ecological Risk Index)
4. 自定义加权风险指数
"""

import numpy as np
from typing import Dict, List, Optional


class RiskCalculator:
    """
    重金属风险指标计算器
    
    功能：
    - 计算连续的风险分数
    - 将风险分数转为分类标签（低/中/高）
    - 提供多种标准的风险评价方法
    """
    
    def __init__(
        self,
        method: str = 'nemerow',
        reference_values: Optional[Dict[str, float]] = None,
        weights: Optional[Dict[str, float]] = None,
        toxicity_coefficients: Optional[Dict[str, float]] = None
    ):
        """
        初始化风险计算器
        
        Args:
            method: 风险评价方法
                - 'single': 单因子污染指数
                - 'nemerow': 内梅罗综合污染指数（推荐）
                - 'ecological': 潜在生态风险指数
                - 'weighted': 自定义加权
            reference_values: 参考标准值字典 {'Al': 100, 'Hg': 0.3, ...}
            weights: 自定义权重字典 {'Al': 0.1, 'Hg': 0.3, ...}
            toxicity_coefficients: 毒性系数字典 {'Hg': 40, 'Cd': 30, ...}
        """
        self.method = method
        
        # 设置参考值
        if reference_values is None:
            self.reference_values = self.get_default_reference_values()
        else:
            self.reference_values = reference_values
        
        # 设置权重
        self.weights = weights
        
        # 设置毒性系数
        if toxicity_coefficients is None and method == 'ecological':
            self.toxicity_coefficients = self.get_default_toxicity_coefficients()
        else:
            self.toxicity_coefficients = toxicity_coefficients
    
    def calculate_risk(
        self, 
        metal_data: np.ndarray, 
        metal_columns: List[str]
    ) -> np.ndarray:
        """
        计算风险指数（连续值）
        
        Args:
            metal_data: 重金属数据矩阵，shape=(n_samples, n_features)
            metal_columns: 元素列名列表
        
        Returns:
            risk_scores: 风险分数数组，shape=(n_samples,)
        """
        if self.method == 'single':
            return self._single_factor_index(metal_data, metal_columns)
        elif self.method == 'nemerow':
            return self._nemerow_index(metal_data, metal_columns)
        elif self.method == 'ecological':
            return self._ecological_risk_index(metal_data, metal_columns)
        elif self.method == 'weighted':
            return self._weighted_risk_index(metal_data, metal_columns)
        else:
            raise ValueError(f"Unknown risk calculation method: {self.method}")
    
    def _single_factor_index(
        self, 
        data: np.ndarray, 
        columns: List[str]
    ) -> np.ndarray:
        """
        单因子污染指数
        
        公式: Pi = Ci / Si
        其中 Ci 为实测浓度，Si 为标准值
        
        风险分数取各元素污染指数的最大值
        """
        # 确保data是2D数组并转为float64
        data = np.atleast_2d(data).astype(np.float64)
        pollution_indices = np.zeros_like(data)
        
        for i, col in enumerate(columns):
            if col in self.reference_values:
                pollution_indices[:, i] = data[:, i] / self.reference_values[col]
            else:
                # 如果没有参考值，假设标准为1
                pollution_indices[:, i] = data[:, i]
        
        # 取最大值作为总体污染指数
        risk_scores = np.max(pollution_indices, axis=1)
        
        return risk_scores
    
    def _nemerow_index(
        self, 
        data: np.ndarray, 
        columns: List[str]
    ) -> np.ndarray:
        """
        内梅罗综合污染指数（推荐方法）
        
        公式: P_nemerow = sqrt((P_avg^2 + P_max^2) / 2)
        其中:
        - P_avg = 平均污染指数
        - P_max = 最大污染指数
        
        优点：综合考虑平均和极值，对异常值敏感
        """
        # 确保data是2D数组并转为float64
        data = np.atleast_2d(data).astype(np.float64)
        pollution_indices = np.zeros_like(data)
        
        for i, col in enumerate(columns):
            if col in self.reference_values:
                pollution_indices[:, i] = data[:, i] / self.reference_values[col]
            else:
                pollution_indices[:, i] = data[:, i]
        
        # 计算平均和最大污染指数
        P_avg = np.mean(pollution_indices, axis=1)
        P_max = np.max(pollution_indices, axis=1)
        
        # 内梅罗指数 - 确保使用float64进行计算
        nemerow_sq = (P_avg**2 + P_max**2) / 2.0
        risk_scores = np.sqrt(nemerow_sq.astype(np.float64))
        
        return risk_scores
    
    def _ecological_risk_index(
        self, 
        data: np.ndarray, 
        columns: List[str]
    ) -> np.ndarray:
        """
        潜在生态风险指数 (Hakanson方法)
        
        公式: RI = Σ(Tr_i * Cf_i)
        其中:
        - Tr_i = 毒性响应系数（考虑元素毒性差异）
        - Cf_i = 污染系数 (Ci / Si)
        
        优点：考虑不同元素的生态毒性
        """
        risk_scores = np.zeros(data.shape[0])
        
        for i, col in enumerate(columns):
            if col in self.toxicity_coefficients and col in self.reference_values:
                Tr = self.toxicity_coefficients[col]
                Cf = data[:, i] / self.reference_values[col]
                risk_scores += Tr * Cf
        
        return risk_scores
    
    def _weighted_risk_index(
        self, 
        data: np.ndarray, 
        columns: List[str]
    ) -> np.ndarray:
        """
        自定义加权风险指数
        
        公式: Risk = Σ(wi * (Ci / Si))
        
        允许用户自定义各元素的权重
        """
        if self.weights is None:
            raise ValueError("Weighted method requires weights parameter")
        
        risk_scores = np.zeros(data.shape[0])
        
        for i, col in enumerate(columns):
            if col in self.weights and col in self.reference_values:
                weight = self.weights[col]
                normalized = data[:, i] / self.reference_values[col]
                risk_scores += weight * normalized
        
        return risk_scores
    
    def categorize_risk(
        self, 
        risk_scores: np.ndarray,
        thresholds: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """
        将连续风险分数转为分类标签
        
        Args:
            risk_scores: 风险分数数组
            thresholds: 阈值字典，如 {'low': 0.7, 'medium': 2.0}
        
        Returns:
            risk_labels: 风险等级数组
                - 0: 低风险
                - 1: 中风险  
                - 2: 高风险
        """
        if thresholds is None:
            # 默认阈值（基于内梅罗指数的标准分级）
            thresholds = {
                'low': 0.7,      # < 0.7: 安全
                'medium': 2.0,   # 0.7-2.0: 警戒
                                 # > 2.0: 污染
            }
        
        labels = np.zeros(len(risk_scores), dtype=int)
        
        # 低风险 -> 中风险
        labels[risk_scores >= thresholds['low']] = 1
        
        # 中风险 -> 高风险
        labels[risk_scores >= thresholds['medium']] = 2
        
        return labels
    
    @staticmethod
    def get_default_reference_values() -> Dict[str, float]:
        """
        获取默认参考标准值
        
        基于中国土壤环境质量标准 GB 15618-2018
        以及河流沉积物质量标准
        
        单位: mg/kg
        
        Returns:
            参考值字典
        """
        return {
            'Al': 100000,  # 铝（背景值）
            'V': 200,      # 钒
            'Cr': 250,     # 铬（总铬，农用地筛选值）
            'Mn': 1500,    # 锰
            'Fe': 50000,   # 铁（背景值）
            'Co': 40,      # 钴
            'Ni': 190,     # 镍（农用地筛选值）
            'Cu': 100,     # 铜（农用地筛选值）
            'Zn': 300,     # 锌（农用地筛选值）
            'As': 25,      # 砷（农用地筛选值）
            'Cd': 0.6,     # 镉（农用地风险筛选值）
            'Hg': 3.4,     # 汞（农用地风险筛选值）
            'Pb': 170      # 铅（农用地筛选值）
        }
    
    @staticmethod
    def get_default_toxicity_coefficients() -> Dict[str, float]:
        """
        获取默认毒性响应系数
        
        基于Hakanson (1980)提出的生态风险评价方法
        
        Returns:
            毒性系数字典
        """
        return {
            'Hg': 40,   # 汞毒性最高
            'Cd': 30,   # 镉次之
            'As': 10,   # 砷
            'Cu': 5,    # 铜
            'Pb': 5,    # 铅
            'Ni': 5,    # 镍
            'Co': 5,    # 钴
            'Cr': 2,    # 铬
            'V': 2,     # 钒
            'Zn': 1,    # 锌
            'Mn': 1,    # 锰
            'Al': 1,    # 铝
            'Fe': 1     # 铁
        }
    
    def get_risk_description(self, risk_score: float) -> str:
        """
        获取风险分数的文字描述
        
        Args:
            risk_score: 风险分数
        
        Returns:
            风险等级描述
        """
        if self.method == 'nemerow':
            if risk_score < 0.7:
                return "安全"
            elif risk_score < 1.0:
                return "警戒"
            elif risk_score < 2.0:
                return "轻度污染"
            elif risk_score < 3.0:
                return "中度污染"
            else:
                return "重度污染"
        else:
            # 通用描述
            if risk_score < 1.0:
                return "低风险"
            elif risk_score < 2.0:
                return "中风险"
            else:
                return "高风险"
