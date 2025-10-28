"""
宏观经济数据获取模块

该模块提供从不同数据源获取宏观经济指标数据的功能。
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import requests
import time
import yaml
from typing import Dict, List, Optional, Union, Any, Tuple
from pathlib import Path

from .market_data import MacroIndicator, MacroData

logger = logging.getLogger(__name__)

class MacroDataFetcher:
    """宏观经济数据获取类，用于从不同数据源获取宏观经济指标数据"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化宏观数据获取器
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
        """
        self.config = self._load_config(config_path)
        self.data_dir = self.config.get('data_dir', 'data/raw/macro')
        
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
            'data_dir': 'data/raw/macro',
            'api': {
                'akshare': {
                    'enabled': True
                },
                'fred': {
                    'enabled': False,
                    'api_key': ''
                },
                'worldbank': {
                    'enabled': False
                }
            },
            'default_start_date': '2010-01-01',
            'retry_count': 3,
            'retry_delay': 2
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
            
            return config
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return default_config
    
    def fetch_macro_indicator(self, indicator_name: str, start_date: Optional[str] = None, 
                             end_date: Optional[str] = None) -> Optional[MacroIndicator]:
        """
        获取单个宏观指标的数据
        
        Args:
            indicator_name: 指标名称
            start_date: 开始日期，格式为YYYY-MM-DD
            end_date: 结束日期，格式为YYYY-MM-DD
            
        Returns:
            宏观指标数据对象，如果获取失败则返回None
        """
        # 设置默认日期
        if start_date is None:
            start_date = self.config.get('default_start_date', '2010-01-01')
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        # 首先尝试从本地文件加载
        local_data = self._load_from_local(indicator_name)
        if local_data is not None:
            # 检查是否需要更新数据
            if local_data.dates and pd.to_datetime(local_data.dates[-1]) >= pd.to_datetime(end_date):
                logger.info(f"从本地加载宏观指标 {indicator_name} 的数据")
                return local_data
            
            # 如果需要更新，则只获取缺失的部分
            if local_data.dates:
                new_start_date = (pd.to_datetime(local_data.dates[-1]) + timedelta(days=1)).strftime('%Y-%m-%d')
                logger.info(f"更新宏观指标 {indicator_name} 的数据，从 {new_start_date} 到 {end_date}")
                
                # 获取新数据
                new_data = self._fetch_from_sources(indicator_name, new_start_date, end_date)
                if new_data is not None:
                    # 合并新旧数据
                    local_data.add_data(new_data.data)
                    # 保存更新后的数据
                    self._save_to_local(local_data)
                    return local_data
        
        # 如果本地没有数据或更新失败，则获取完整数据
        data = self._fetch_from_sources(indicator_name, start_date, end_date)
        if data is not None:
            # 保存到本地
            self._save_to_local(data)
        
        return data
    
    def fetch_multiple_indicators(self, indicator_names: List[str], start_date: Optional[str] = None,
                                 end_date: Optional[str] = None) -> MacroData:
        """
        获取多个宏观指标的数据
        
        Args:
            indicator_names: 指标名称列表
            start_date: 开始日期，格式为YYYY-MM-DD
            end_date: 结束日期，格式为YYYY-MM-DD
            
        Returns:
            宏观经济数据对象
        """
        macro_data = MacroData()
        
        for name in indicator_names:
            indicator_data = self.fetch_macro_indicator(name, start_date, end_date)
            if indicator_data is not None:
                macro_data.add_indicator(indicator_data)
        
        return macro_data
    
    def _fetch_from_sources(self, indicator_name: str, start_date: str, 
                           end_date: str) -> Optional[MacroIndicator]:
        """
        从配置的数据源获取宏观指标数据
        
        Args:
            indicator_name: 指标名称
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            宏观指标数据对象，如果所有数据源都获取失败则返回None
        """
        # 按照配置的优先级尝试不同数据源
        api_config = self.config.get('api', {})
        
        # 尝试使用AKShare
        if api_config.get('akshare', {}).get('enabled', False):
            data = self._fetch_from_akshare(indicator_name, start_date, end_date)
            if data is not None:
                return data
        
        # 尝试使用FRED
        if api_config.get('fred', {}).get('enabled', False):
            data = self._fetch_from_fred(indicator_name, start_date, end_date)
            if data is not None:
                return data
        
        # 尝试使用World Bank
        if api_config.get('worldbank', {}).get('enabled', False):
            data = self._fetch_from_worldbank(indicator_name, start_date, end_date)
            if data is not None:
                return data
        
        logger.error(f"从所有数据源获取宏观指标 {indicator_name} 的数据失败")
        return None
    
    def _fetch_from_akshare(self, indicator_name: str, start_date: str, 
                           end_date: str) -> Optional[MacroIndicator]:
        """
        从AKShare获取宏观指标数据
        
        Args:
            indicator_name: 指标名称
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            宏观指标数据对象，如果获取失败则返回None
        """
        try:
            import akshare as ak
            
            # 根据指标名称调用不同的API
            df = None
            
            # 中国GDP数据
            if indicator_name == 'cn_gdp':
                df = ak.macro_china_gdp()
                if not df.empty:
                    df = df.rename(columns={'季度': 'date', '国内生产总值-绝对值': 'value'})
            
            # 中国CPI数据
            elif indicator_name == 'cn_cpi':
                df = ak.macro_china_cpi_monthly()
                if not df.empty:
                    df = df.rename(columns={'月份': 'date', '全国居民消费价格指数(上年同月=100)': 'value'})
            
            # 中国PPI数据
            elif indicator_name == 'cn_ppi':
                df = ak.macro_china_ppi_yearly()
                if not df.empty:
                    df = df.rename(columns={'年份': 'date', '工业品出厂价格指数': 'value'})
            
            # 中国利率数据
            elif indicator_name == 'cn_interest_rate':
                df = ak.macro_china_lpr()
                if not df.empty:
                    df = df.rename(columns={'日期': 'date', 'LPR-1年': 'value'})
            
            # 美国GDP数据
            elif indicator_name == 'us_gdp':
                df = ak.macro_usa_gdp_monthly()
                if not df.empty:
                    df = df.rename(columns={'月份': 'date', '国内生产总值': 'value'})
            
            # 美国CPI数据
            elif indicator_name == 'us_cpi':
                df = ak.macro_usa_cpi_monthly()
                if not df.empty:
                    df = df.rename(columns={'月份': 'date', '同比': 'value'})
            
            # 美国失业率
            elif indicator_name == 'us_unemployment':
                df = ak.macro_usa_unemployment_rate()
                if not df.empty:
                    df = df.rename(columns={'日期': 'date', '失业率': 'value'})
            
            # 美国非农就业人数
            elif indicator_name == 'us_non_farm':
                df = ak.macro_usa_non_farm()
                if not df.empty:
                    df = df.rename(columns={'月份': 'date', '非农就业人数': 'value'})
            
            # 如果没有匹配的指标
            if df is None or df.empty:
                logger.warning(f"AKShare没有返回宏观指标 {indicator_name} 的数据")
                return None
            
            # 确保数据包含必要的列
            if 'date' not in df.columns or 'value' not in df.columns:
                logger.error(f"AKShare返回的数据格式不正确，缺少必要的列")
                return None
            
            # 过滤日期范围
            df['date'] = pd.to_datetime(df['date'])
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            df = df[(df['date'] >= start) & (df['date'] <= end)]
            
            # 转换日期格式为字符串
            df['date'] = df['date'].dt.strftime('%Y-%m-%d')
            
            # 创建MacroIndicator对象
            macro_indicator = MacroIndicator(indicator_name, df)
            logger.info(f"从AKShare获取宏观指标 {indicator_name} 的数据成功，共 {len(df)} 条记录")
            
            return macro_indicator
            
        except ImportError:
            logger.error("AKShare库未安装，请使用pip install akshare安装")
            return None
        except Exception as e:
            logger.error(f"从AKShare获取数据时发生错误: {e}")
            return None
    
    def _fetch_from_fred(self, indicator_name: str, start_date: str, 
                        end_date: str) -> Optional[MacroIndicator]:
        """
        从FRED获取宏观指标数据
        
        Args:
            indicator_name: 指标名称
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            宏观指标数据对象，如果获取失败则返回None
        """
        try:
            from fredapi import Fred
            
            # 获取API密钥
            api_key = self.config.get('api', {}).get('fred', {}).get('api_key', '')
            if not api_key:
                logger.error("FRED API密钥未配置")
                return None
            
            # 初始化FRED API
            fred = Fred(api_key=api_key)
            
            # 根据指标名称获取FRED系列ID
            series_id = None
            
            # 美国GDP
            if indicator_name == 'us_gdp':
                series_id = 'GDP'
            # 美国CPI
            elif indicator_name == 'us_cpi':
                series_id = 'CPIAUCSL'
            # 美国失业率
            elif indicator_name == 'us_unemployment':
                series_id = 'UNRATE'
            # 美国联邦基金利率
            elif indicator_name == 'us_fed_rate':
                series_id = 'FEDFUNDS'
            # 美国10年期国债收益率
            elif indicator_name == 'us_10y_treasury':
                series_id = 'DGS10'
            
            if series_id is None:
                logger.warning(f"未找到宏观指标 {indicator_name} 对应的FRED系列ID")
                return None
            
            # 获取数据
            df = fred.get_series(series_id, start_date=start_date, end_date=end_date)
            
            if df.empty:
                logger.warning(f"FRED没有返回宏观指标 {indicator_name} 的数据")
                return None
            
            # 转换为DataFrame
            df = df.reset_index()
            df.columns = ['date', 'value']
            
            # 转换日期格式
            df['date'] = df['date'].dt.strftime('%Y-%m-%d')
            
            # 创建MacroIndicator对象
            macro_indicator = MacroIndicator(indicator_name, df)
            logger.info(f"从FRED获取宏观指标 {indicator_name} 的数据成功，共 {len(df)} 条记录")
            
            return macro_indicator
            
        except ImportError:
            logger.error("fredapi库未安装，请使用pip install fredapi安装")
            return None
        except Exception as e:
            logger.error(f"从FRED获取数据时发生错误: {e}")
            return None
    
    def _fetch_from_worldbank(self, indicator_name: str, start_date: str, 
                             end_date: str) -> Optional[MacroIndicator]:
        """
        从World Bank获取宏观指标数据
        
        Args:
            indicator_name: 指标名称
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            宏观指标数据对象，如果获取失败则返回None
        """
        try:
            import wbdata
            
            # 根据指标名称获取World Bank指标代码
            indicator_code = None
            country = 'CHN'  # 默认为中国
            
            # 中国GDP
            if indicator_name == 'cn_gdp':
                indicator_code = 'NY.GDP.MKTP.CD'
            # 中国CPI
            elif indicator_name == 'cn_cpi':
                indicator_code = 'FP.CPI.TOTL.ZG'
            # 中国人均GDP
            elif indicator_name == 'cn_gdp_per_capita':
                indicator_code = 'NY.GDP.PCAP.CD'
            # 美国GDP
            elif indicator_name == 'us_gdp':
                indicator_code = 'NY.GDP.MKTP.CD'
                country = 'USA'
            # 美国CPI
            elif indicator_name == 'us_cpi':
                indicator_code = 'FP.CPI.TOTL.ZG'
                country = 'USA'
            
            if indicator_code is None:
                logger.warning(f"未找到宏观指标 {indicator_name} 对应的World Bank指标代码")
                return None
            
            # 解析日期
            start_year = int(start_date.split('-')[0])
            end_year = int(end_date.split('-')[0])
            
            # 获取数据
            data = wbdata.get_data(indicator_code, country=country, 
                                  data_date=(f"{start_year}:{end_year}"))
            
            if not data:
                logger.warning(f"World Bank没有返回宏观指标 {indicator_name} 的数据")
                return None
            
            # 转换为DataFrame
            df = pd.DataFrame(data)
            df = df[['date', 'value']]
            
            # 转换日期格式
            df['date'] = df['date'].apply(lambda x: f"{x}-01-01")  # World Bank数据通常是年度数据
            
            # 创建MacroIndicator对象
            macro_indicator = MacroIndicator(indicator_name, df)
            logger.info(f"从World Bank获取宏观指标 {indicator_name} 的数据成功，共 {len(df)} 条记录")
            
            return macro_indicator
            
        except ImportError:
            logger.error("wbdata库未安装，请使用pip install wbdata安装")
            return None
        except Exception as e:
            logger.error(f"从World Bank获取数据时发生错误: {e}")
            return None
    
    def _load_from_local(self, indicator_name: str) -> Optional[MacroIndicator]:
        """
        从本地文件加载宏观指标数据
        
        Args:
            indicator_name: 指标名称
            
        Returns:
            宏观指标数据对象，如果文件不存在则返回None
        """
        file_path = os.path.join(self.data_dir, f"{indicator_name}.csv")
        if not os.path.exists(file_path):
            return None
        
        try:
            return MacroIndicator.load(indicator_name, file_path)
        except Exception as e:
            logger.error(f"从本地加载宏观指标 {indicator_name} 的数据失败: {e}")
            return None
    
    def _save_to_local(self, indicator: MacroIndicator) -> bool:
        """
        保存宏观指标数据到本地文件
        
        Args:
            indicator: 宏观指标数据对象
            
        Returns:
            是否保存成功
        """
        try:
            indicator.save(self.data_dir)
            return True
        except Exception as e:
            logger.error(f"保存宏观指标 {indicator.name} 的数据到本地失败: {e}")
            return False
    
    def get_available_indicators(self) -> Dict[str, str]:
        """
        获取可用的宏观指标列表
        
        Returns:
            指标代码和描述的字典
        """
        indicators = {
            # 中国宏观指标
            'cn_gdp': '中国国内生产总值',
            'cn_cpi': '中国消费者价格指数',
            'cn_ppi': '中国生产者价格指数',
            'cn_interest_rate': '中国贷款市场报价利率',
            'cn_m2': '中国M2货币供应量',
            
            # 美国宏观指标
            'us_gdp': '美国国内生产总值',
            'us_cpi': '美国消费者价格指数',
            'us_unemployment': '美国失业率',
            'us_non_farm': '美国非农就业人数',
            'us_fed_rate': '美国联邦基金利率',
            'us_10y_treasury': '美国10年期国债收益率'
        }
        
        return indicators