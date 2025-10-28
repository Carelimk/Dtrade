"""
宏观经济数据结构模块

该模块定义了宏观经济指标的数据结构和操作方法。
"""

from typing import Dict, List, Optional, Union, Any
import pandas as pd
import numpy as np
from datetime import datetime
import os
import logging

logger = logging.getLogger(__name__)

class MacroIndicator:
    """
    宏观经济指标类，用于存储和处理单个宏观指标的数据
    """
    
    def __init__(self, name: str, data: Optional[pd.DataFrame] = None):
        """
        初始化宏观指标对象
        
        Args:
            name: 指标名称
            data: 指标数据DataFrame，包含日期和值
        """
        self.name = name
        self.data = data if data is not None else pd.DataFrame()
        
        # 确保数据按日期排序
        if not self.data.empty and 'date' in self.data.columns:
            self.data['date'] = pd.to_datetime(self.data['date'])
            self.data.sort_values('date', inplace=True)
            self.data.reset_index(drop=True, inplace=True)
    
    @property
    def dates(self) -> List[datetime]:
        """获取所有日期"""
        if self.data.empty or 'date' not in self.data.columns:
            return []
        return self.data['date'].tolist()
    
    @property
    def values(self) -> np.ndarray:
        """获取指标值"""
        if self.data.empty or 'value' not in self.data.columns:
            return np.array([])
        return self.data['value'].values
    
    def get_data_by_date_range(self, start_date: Union[str, datetime], 
                              end_date: Union[str, datetime]) -> pd.DataFrame:
        """
        获取指定日期范围内的数据
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            指定日期范围内的数据
        """
        if self.data.empty or 'date' not in self.data.columns:
            return pd.DataFrame()
        
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        mask = (self.data['date'] >= start_date) & (self.data['date'] <= end_date)
        return self.data[mask].copy()
    
    def add_data(self, new_data: pd.DataFrame) -> None:
        """
        添加新数据
        
        Args:
            new_data: 要添加的新数据
        """
        if new_data.empty:
            return
        
        # 确保新数据有日期列
        if 'date' not in new_data.columns:
            logger.error("新数据缺少日期列")
            return
        
        # 转换日期格式
        new_data = new_data.copy()
        new_data['date'] = pd.to_datetime(new_data['date'])
        
        # 如果当前数据为空，直接赋值
        if self.data.empty:
            self.data = new_data.sort_values('date').reset_index(drop=True)
            return
        
        # 合并数据并去重
        combined = pd.concat([self.data, new_data])
        combined['date'] = pd.to_datetime(combined['date'])
        combined = combined.drop_duplicates(subset=['date']).sort_values('date')
        self.data = combined.reset_index(drop=True)
    
    def save(self, directory: str) -> str:
        """
        保存数据到CSV文件
        
        Args:
            directory: 保存目录
            
        Returns:
            保存的文件路径
        """
        os.makedirs(directory, exist_ok=True)
        file_path = os.path.join(directory, f"{self.name}.csv")
        self.data.to_csv(file_path, index=False)
        logger.info(f"宏观指标 {self.name} 数据已保存到 {file_path}")
        return file_path
    
    @classmethod
    def load(cls, name: str, file_path: str) -> 'MacroIndicator':
        """
        从CSV文件加载数据
        
        Args:
            name: 指标名称
            file_path: 文件路径
            
        Returns:
            加载的MacroIndicator对象
        """
        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            return cls(name)
        
        try:
            data = pd.read_csv(file_path)
            logger.info(f"从 {file_path} 加载宏观指标 {name} 数据")
            return cls(name, data)
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            return cls(name)


class MacroData:
    """
    宏观经济数据类，用于管理多个宏观指标的数据
    """
    
    def __init__(self):
        """初始化宏观经济数据对象"""
        self.indicators: Dict[str, MacroIndicator] = {}
    
    def add_indicator(self, indicator: MacroIndicator) -> None:
        """
        添加宏观指标数据
        
        Args:
            indicator: 宏观指标对象
        """
        self.indicators[indicator.name] = indicator
    
    def get_indicator(self, name: str) -> Optional[MacroIndicator]:
        """
        获取指定宏观指标的数据
        
        Args:
            name: 指标名称
            
        Returns:
            宏观指标对象，如果不存在则返回None
        """
        return self.indicators.get(name)
    
    def get_all_indicators(self) -> List[str]:
        """获取所有宏观指标名称"""
        return list(self.indicators.keys())
    
    def get_aligned_data(self, indicators: Optional[List[str]] = None) -> pd.DataFrame:
        """
        获取对齐的多指标数据
        
        Args:
            indicators: 要包含的指标名称列表，如果为None则包含所有指标
            
        Returns:
            对齐后的多指标数据
        """
        if not self.indicators:
            return pd.DataFrame()
        
        # 确定要处理的指标
        if indicators is None:
            indicators = self.get_all_indicators()
        else:
            # 过滤掉不存在的指标
            indicators = [i for i in indicators if i in self.indicators]
        
        if not indicators:
            return pd.DataFrame()
        
        # 收集所有日期
        all_dates = set()
        for name in indicators:
            all_dates.update(self.indicators[name].dates)
        
        all_dates = sorted(all_dates)
        if not all_dates:
            return pd.DataFrame()
        
        # 创建结果DataFrame
        result = pd.DataFrame({'date': all_dates})
        
        # 添加每个指标的数据
        for name in indicators:
            indicator_data = self.indicators[name].data
            
            if 'value' not in indicator_data.columns:
                continue
            
            # 合并数据
            indicator_subset = indicator_data[['date', 'value']].rename(columns={'value': name})
            result = pd.merge(result, indicator_subset, on='date', how='left')
        
        return result.sort_values('date').reset_index(drop=True)
    
    def save_all(self, directory: str) -> None:
        """
        保存所有宏观指标数据
        
        Args:
            directory: 保存目录
        """
        os.makedirs(directory, exist_ok=True)
        for name, indicator in self.indicators.items():
            indicator.save(directory)
        
        # 保存指标列表
        indicators_file = os.path.join(directory, "indicators.txt")
        with open(indicators_file, 'w') as f:
            for name in self.get_all_indicators():
                f.write(f"{name}\n")
        
        logger.info(f"所有宏观指标数据已保存到 {directory}")
    
    @classmethod
    def load_all(cls, directory: str) -> 'MacroData':
        """
        加载所有宏观指标数据
        
        Args:
            directory: 数据目录
            
        Returns:
            加载的MacroData对象
        """
        macro_data = cls()
        
        # 检查目录是否存在
        if not os.path.exists(directory):
            logger.error(f"目录不存在: {directory}")
            return macro_data
        
        # 检查是否有指标列表文件
        indicators_file = os.path.join(directory, "indicators.txt")
        if os.path.exists(indicators_file):
            with open(indicators_file, 'r') as f:
                indicators = [line.strip() for line in f.readlines()]
        else:
            # 如果没有指标列表文件，则查找所有CSV文件
            indicators = [os.path.splitext(f)[0] for f in os.listdir(directory) if f.endswith('.csv') and f != "indicators.csv"]
        
        # 加载每个指标的数据
        for name in indicators:
            file_path = os.path.join(directory, f"{name}.csv")
            if os.path.exists(file_path):
                indicator = MacroIndicator.load(name, file_path)
                macro_data.add_indicator(indicator)
        
        logger.info(f"从 {directory} 加载了 {len(macro_data.indicators)} 个宏观指标的数据")
        return macro_data