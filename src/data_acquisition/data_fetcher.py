"""
数据获取模块的基础接口

该模块定义了数据获取的抽象接口，用于从不同数据源获取股票和宏观经济数据。
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
import pandas as pd
import os
import logging

logger = logging.getLogger(__name__)

class DataFetcher(ABC):
    """
    数据获取的抽象基类，定义了获取数据的通用接口
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化数据获取器
        
        Args:
            config: 配置参数字典，包含数据源、保存路径等信息
        """
        self.config = config
        self.data_dir = config.get('data_dir', 'data/raw')
        os.makedirs(self.data_dir, exist_ok=True)
    
    @abstractmethod
    def fetch_data(self, start_date: Union[str, datetime], end_date: Union[str, datetime], 
                  symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        获取指定时间范围和股票代码的数据
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            symbols: 股票代码列表，如果为None则获取所有可用数据
            
        Returns:
            包含请求数据的DataFrame
        """
        pass
    
    @abstractmethod
    def save_data(self, data: pd.DataFrame, filename: str) -> str:
        """
        保存数据到本地文件
        
        Args:
            data: 要保存的数据
            filename: 文件名
            
        Returns:
            保存的文件路径
        """
        pass
    
    @abstractmethod
    def load_data(self, filename: str) -> pd.DataFrame:
        """
        从本地文件加载数据
        
        Args:
            filename: 文件名
            
        Returns:
            加载的数据
        """
        pass


class StockDataFetcher(DataFetcher):
    """
    股票数据获取器，用于获取股票价格、交易量等数据
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化股票数据获取器
        
        Args:
            config: 配置参数字典
        """
        super().__init__(config)
        self.stock_data_dir = os.path.join(self.data_dir, 'stocks')
        os.makedirs(self.stock_data_dir, exist_ok=True)
    
    def fetch_data(self, start_date: Union[str, datetime], end_date: Union[str, datetime], 
                  symbols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        获取股票数据
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            symbols: 股票代码列表
            
        Returns:
            股票数据DataFrame
        """
        # 这里将根据配置的数据源实现具体的获取逻辑
        # 例如从CSV文件、API或数据库获取
        logger.info(f"获取股票数据: {symbols}, 从 {start_date} 到 {end_date}")
        
        # 示例实现，实际应用中需要替换为真实数据源
        # 返回空DataFrame作为占位符
        return pd.DataFrame()
    
    def save_data(self, data: pd.DataFrame, filename: str) -> str:
        """
        保存股票数据到CSV文件
        
        Args:
            data: 股票数据
            filename: 文件名
            
        Returns:
            保存的文件路径
        """
        file_path = os.path.join(self.stock_data_dir, filename)
        data.to_csv(file_path, index=False)
        logger.info(f"股票数据已保存到: {file_path}")
        return file_path
    
    def load_data(self, filename: str) -> pd.DataFrame:
        """
        从CSV文件加载股票数据
        
        Args:
            filename: 文件名
            
        Returns:
            股票数据DataFrame
        """
        file_path = os.path.join(self.stock_data_dir, filename)
        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            return pd.DataFrame()
        
        logger.info(f"从 {file_path} 加载股票数据")
        return pd.read_csv(file_path)


class MacroDataFetcher(DataFetcher):
    """
    宏观经济数据获取器，用于获取GDP、利率等宏观经济指标
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化宏观数据获取器
        
        Args:
            config: 配置参数字典
        """
        super().__init__(config)
        self.macro_data_dir = os.path.join(self.data_dir, 'macro')
        os.makedirs(self.macro_data_dir, exist_ok=True)
    
    def fetch_data(self, start_date: Union[str, datetime], end_date: Union[str, datetime], 
                  indicators: Optional[List[str]] = None) -> pd.DataFrame:
        """
        获取宏观经济数据
        
        Args:
            start_date: 开始日期
            end_date: 结束日期
            indicators: 宏观指标列表，如GDP、CPI等
            2
        Returns:
            宏观数据DataFrame
        """
        # 这里将根据配置的数据源实现具体的获取逻辑
        logger.info(f"获取宏观数据: {indicators}, 从 {start_date} 到 {end_date}")
        
        # 示例实现，实际应用中需要替换为真实数据源
        return pd.DataFrame()
    
    def save_data(self, data: pd.DataFrame, filename: str) -> str:
        """
        保存宏观数据到CSV文件
        
        Args:
            data: 宏观数据
            filename: 文件名
            
        Returns:
            保存的文件路径
        """
        file_path = os.path.join(self.macro_data_dir, filename)
        data.to_csv(file_path, index=False)
        logger.info(f"宏观数据已保存到: {file_path}")
        return file_path
    
    def load_data(self, filename: str) -> pd.DataFrame:
        """
        从CSV文件加载宏观数据
        
        Args:
            filename: 文件名
            
        Returns:
            宏观数据DataFrame
        """
        file_path = os.path.join(self.macro_data_dir, filename)
        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            return pd.DataFrame()
        
        logger.info(f"从 {file_path} 加载宏观数据")
        return pd.read_csv(file_path)