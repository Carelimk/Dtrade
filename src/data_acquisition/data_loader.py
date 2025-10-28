"""
数据加载模块

该模块提供统一的数据加载接口，用于加载和管理各种数据源的数据。
"""

import os
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Union, Any, Tuple
import yaml
from pathlib import Path

from .stock_data import StockData, MarketData
from .market_data import MacroIndicator, MacroData
from .stock_fetcher import StockDataFetcher
from .macro_fetcher import MacroDataFetcher
from .data_processor import DataProcessor

logger = logging.getLogger(__name__)

class DataLoader:
    """数据加载器，提供统一的数据加载接口"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化数据加载器
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
        """
        self.config = self._load_config(config_path)
        self.data_dir = self.config.get('data_dir', 'data')
        
        # 初始化数据获取器
        self.stock_fetcher = StockDataFetcher(config_path)
        self.macro_fetcher = MacroDataFetcher(config_path)
        
        # 初始化数据处理器
        self.processor = DataProcessor(config_path)
        
        # 确保数据目录存在
        os.makedirs(self.data_dir, exist_ok=True)
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            配置字典
        """
        default_config = {
            'data_dir': 'data',
            'stock_data_dir': 'data/stock',
            'macro_data_dir': 'data/macro',
            'processed_dir': 'data/processed',
            'default_start_date': '2010-01-01',
            'default_end_date': None,  # None表示当前日期
            'update_frequency': 'daily',  # 可选: daily, weekly, monthly
            'data_source': {
                'stock': 'baostock',  # 可选: baostock, tushare, akshare
                'macro': 'akshare'    # 可选: akshare, fred, worldbank
            }
        }
        
        if config_path is None or not os.path.exists(config_path):
            logger.warning(f"配置文件不存在，使用默认配置")
            return default_config
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # 合并默认配置
            for key, value in default_config.items():
                if key not in config:
                    config[key] = value
                elif isinstance(value, dict):
                    for k, v in value.items():
                        if k not in config[key]:
                            config[key][k] = v
            
            return config
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return default_config
    
    def load_stock_data(self, code: str, start_date: Optional[str] = None, 
                       end_date: Optional[str] = None, force_update: bool = False) -> StockData:
        """
        加载单个股票数据
        
        Args:
            code: 股票代码
            start_date: 开始日期，如果为None则使用配置中的默认值
            end_date: 结束日期，如果为None则使用当前日期
            force_update: 是否强制更新数据
            
        Returns:
            股票数据对象
        """
        # 使用配置中的默认值
        if start_date is None:
            start_date = self.config.get('default_start_date', '2010-01-01')
        
        # 获取股票数据
        stock_data = self.stock_fetcher.fetch_stock_data(code, start_date, end_date, force_update)
        
        return stock_data
    
    def load_market_data(self, codes: List[str], start_date: Optional[str] = None,
                        end_date: Optional[str] = None, force_update: bool = False) -> MarketData:
        """
        加载多个股票数据
        
        Args:
            codes: 股票代码列表
            start_date: 开始日期，如果为None则使用配置中的默认值
            end_date: 结束日期，如果为None则使用当前日期
            force_update: 是否强制更新数据
            
        Returns:
            市场数据对象
        """
        # 使用配置中的默认值
        if start_date is None:
            start_date = self.config.get('default_start_date', '2010-01-01')
        
        # 获取市场数据
        market_data = MarketData()
        
        for code in codes:
            stock_data = self.load_stock_data(code, start_date, end_date, force_update)
            if not stock_data.data.empty:
                market_data.add_stock(stock_data)
        
        return market_data
    
    def load_macro_data(self, indicators: List[str], start_date: Optional[str] = None,
                       end_date: Optional[str] = None, force_update: bool = False) -> MacroData:
        """
        加载宏观经济数据
        
        Args:
            indicators: 指标名称列表
            start_date: 开始日期，如果为None则使用配置中的默认值
            end_date: 结束日期，如果为None则使用当前日期
            force_update: 是否强制更新数据
            
        Returns:
            宏观经济数据对象
        """
        # 使用配置中的默认值
        if start_date is None:
            start_date = self.config.get('default_start_date', '2010-01-01')
        
        # 获取宏观经济数据
        macro_data = MacroData()
        
        for indicator in indicators:
            indicator_data = self.macro_fetcher.fetch_indicator(indicator, start_date, end_date, force_update)
            if indicator_data is not None and not indicator_data.data.empty:
                macro_data.add_indicator(indicator_data)
        
        return macro_data
    
    def prepare_data_for_model(self, stock_codes: List[str], macro_indicators: List[str],
                              start_date: Optional[str] = None, end_date: Optional[str] = None,
                              target_col: str = 'close', force_update: bool = False) -> Dict:
        """
        准备模型训练数据
        
        Args:
            stock_codes: 股票代码列表
            macro_indicators: 宏观指标列表
            start_date: 开始日期
            end_date: 结束日期
            target_col: 目标列名
            force_update: 是否强制更新数据
            
        Returns:
            模型训练数据字典
        """
        # 加载股票数据
        market_data = self.load_market_data(stock_codes, start_date, end_date, force_update)
        
        # 加载宏观经济数据
        macro_data = self.load_macro_data(macro_indicators, start_date, end_date, force_update)
        
        # 处理股票数据
        processed_stocks = {}
        for code, stock_data in market_data.stocks.items():
            processed_df = self.processor.process_stock_data(stock_data)
            if not processed_df.empty:
                processed_stocks[code] = processed_df
        
        # 处理宏观经济数据
        processed_macro = self.processor.process_macro_data(macro_data)
        
        # 准备每个股票的模型数据
        model_data = {}
        
        for code, stock_df in processed_stocks.items():
            # 合并股票数据和宏观经济数据
            merged_df = self.processor.merge_stock_and_macro(stock_df, processed_macro)
            
            if merged_df.empty:
                logger.warning(f"股票 {code} 的合并数据为空")
                continue
            
            # 归一化数据
            normalized_df, norm_params = self.processor.normalize_data(merged_df)
            
            # 准备iTransformer模型数据
            itransformer_data = self.processor.prepare_itransformer_data(normalized_df, target_col=target_col)
            
            # 添加归一化参数
            itransformer_data['norm_params'] = norm_params
            
            # 保存到结果字典
            model_data[code] = itransformer_data
        
        return model_data
    
    def save_model_data(self, model_data: Dict, file_name: str) -> str:
        """
        保存模型数据
        
        Args:
            model_data: 模型数据字典
            file_name: 文件名
            
        Returns:
            保存的文件路径
        """
        return self.processor.save_processed_data(model_data, file_name)
    
    def load_model_data(self, file_name: str) -> Dict:
        """
        加载模型数据
        
        Args:
            file_name: 文件名
            
        Returns:
            模型数据字典
        """
        return self.processor.load_processed_data(file_name)