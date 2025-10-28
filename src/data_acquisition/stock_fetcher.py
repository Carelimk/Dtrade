"""
股票数据获取模块

该模块提供从不同数据源获取股票数据的功能。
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

from .stock_data import StockData, MarketData

logger = logging.getLogger(__name__)

class StockDataFetcher:
    """股票数据获取类，用于从不同数据源获取股票数据"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化股票数据获取器
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
        """
        self.config = self._load_config(config_path)
        self.data_dir = self.config.get('data_dir', 'data/raw/stock')
        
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
            'data_dir': 'data/raw/stock',
            'api': {
                'baostock': {
                    'enabled': True
                },
                'tushare': {
                    'enabled': False,
                    'token': ''
                },
                'akshare': {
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
    
    def fetch_stock_daily(self, stock_code: str, start_date: Optional[str] = None, 
                         end_date: Optional[str] = None) -> Optional[StockData]:
        """
        获取单个股票的日线数据
        
        Args:
            stock_code: 股票代码
            start_date: 开始日期，格式为YYYY-MM-DD
            end_date: 结束日期，格式为YYYY-MM-DD
            
        Returns:
            股票数据对象，如果获取失败则返回None
        """
        # 设置默认日期
        if start_date is None:
            start_date = self.config.get('default_start_date', '2010-01-01')
        
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        # 尝试从不同数据源获取数据
        data = None
        
        # 首先尝试从本地文件加载
        local_data = self._load_from_local(stock_code)
        if local_data is not None:
            # 检查是否需要更新数据
            if local_data.dates and pd.to_datetime(local_data.dates[-1]) >= pd.to_datetime(end_date):
                logger.info(f"从本地加载股票 {stock_code} 的数据")
                return local_data
            
            # 如果需要更新，则只获取缺失的部分
            if local_data.dates:
                new_start_date = (pd.to_datetime(local_data.dates[-1]) + timedelta(days=1)).strftime('%Y-%m-%d')
                logger.info(f"更新股票 {stock_code} 的数据，从 {new_start_date} 到 {end_date}")
                
                # 获取新数据
                new_data = self._fetch_from_sources(stock_code, new_start_date, end_date)
                if new_data is not None:
                    # 合并新旧数据
                    local_data.add_data(new_data.data)
                    # 保存更新后的数据
                    self._save_to_local(local_data)
                    return local_data
        
        # 如果本地没有数据或更新失败，则获取完整数据
        data = self._fetch_from_sources(stock_code, start_date, end_date)
        if data is not None:
            # 保存到本地
            self._save_to_local(data)
        
        return data
    
    def fetch_multiple_stocks(self, stock_codes: List[str], start_date: Optional[str] = None,
                             end_date: Optional[str] = None) -> MarketData:
        """
        获取多个股票的日线数据
        
        Args:
            stock_codes: 股票代码列表
            start_date: 开始日期，格式为YYYY-MM-DD
            end_date: 结束日期，格式为YYYY-MM-DD
            
        Returns:
            市场数据对象
        """
        market_data = MarketData()
        
        for code in stock_codes:
            stock_data = self.fetch_stock_daily(code, start_date, end_date)
            if stock_data is not None:
                market_data.add_stock(stock_data)
        
        return market_data
    
    def _fetch_from_sources(self, stock_code: str, start_date: str, 
                           end_date: str) -> Optional[StockData]:
        """
        从配置的数据源获取股票数据
        
        Args:
            stock_code: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            股票数据对象，如果所有数据源都获取失败则返回None
        """
        # 按照配置的优先级尝试不同数据源
        api_config = self.config.get('api', {})
        
        # 尝试使用BaoStock
        if api_config.get('baostock', {}).get('enabled', False):
            data = self._fetch_from_baostock(stock_code, start_date, end_date)
            if data is not None:
                return data
        
        # 尝试使用Tushare
        if api_config.get('tushare', {}).get('enabled', False):
            data = self._fetch_from_tushare(stock_code, start_date, end_date)
            if data is not None:
                return data
        
        # 尝试使用AKShare
        if api_config.get('akshare', {}).get('enabled', False):
            data = self._fetch_from_akshare(stock_code, start_date, end_date)
            if data is not None:
                return data
        
        logger.error(f"从所有数据源获取股票 {stock_code} 的数据失败")
        return None
    
    def _fetch_from_baostock(self, stock_code: str, start_date: str, 
                            end_date: str) -> Optional[StockData]:
        """
        从BaoStock获取股票数据
        
        Args:
            stock_code: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            股票数据对象，如果获取失败则返回None
        """
        try:
            import baostock as bs
            
            # 登录系统
            lg = bs.login()
            if lg.error_code != '0':
                logger.error(f"BaoStock登录失败: {lg.error_msg}")
                return None
            
            # 获取股票数据
            rs = bs.query_history_k_data_plus(
                stock_code,
                "date,open,high,low,close,volume,amount,turn,pctChg",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="2"  # 复权类型，1：后复权，2：前复权，3：不复权
            )
            
            if rs.error_code != '0':
                logger.error(f"BaoStock获取数据失败: {rs.error_msg}")
                bs.logout()
                return None
            
            # 处理数据
            data_list = []
            while (rs.next()):
                data_list.append(rs.get_row_data())
            
            # 登出系统
            bs.logout()
            
            if not data_list:
                logger.warning(f"BaoStock没有返回股票 {stock_code} 的数据")
                return None
            
            # 转换为DataFrame
            df = pd.DataFrame(data_list, columns=rs.fields)
            
            # 转换数据类型
            numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg']
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 创建StockData对象
            stock_data = StockData(stock_code, df)
            logger.info(f"从BaoStock获取股票 {stock_code} 的数据成功，共 {len(df)} 条记录")
            
            return stock_data
            
        except ImportError:
            logger.error("BaoStock库未安装，请使用pip install baostock安装")
            return None
        except Exception as e:
            logger.error(f"从BaoStock获取数据时发生错误: {e}")
            return None
    
    def _fetch_from_tushare(self, stock_code: str, start_date: str, 
                           end_date: str) -> Optional[StockData]:
        """
        从Tushare获取股票数据
        
        Args:
            stock_code: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            股票数据对象，如果获取失败则返回None
        """
        try:
            import tushare as ts
            
            # 获取token
            token = self.config.get('api', {}).get('tushare', {}).get('token', '')
            if not token:
                logger.error("Tushare token未配置")
                return None
            
            # 设置token
            ts.set_token(token)
            pro = ts.pro_api()
            
            # 转换股票代码格式
            if stock_code.startswith('sh.') or stock_code.startswith('sz.'):
                ts_code = stock_code[3:] + '.SH' if stock_code.startswith('sh.') else stock_code[3:] + '.SZ'
            else:
                ts_code = stock_code
            
            # 获取股票数据
            df = pro.daily(ts_code=ts_code, start_date=start_date.replace('-', ''), 
                          end_date=end_date.replace('-', ''))
            
            if df.empty:
                logger.warning(f"Tushare没有返回股票 {stock_code} 的数据")
                return None
            
            # 重命名列
            df = df.rename(columns={
                'trade_date': 'date',
                'vol': 'volume',
                'pct_chg': 'pctChg'
            })
            
            # 转换日期格式
            df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
            
            # 按日期排序
            df = df.sort_values('date').reset_index(drop=True)
            
            # 创建StockData对象
            stock_data = StockData(stock_code, df)
            logger.info(f"从Tushare获取股票 {stock_code} 的数据成功，共 {len(df)} 条记录")
            
            return stock_data
            
        except ImportError:
            logger.error("Tushare库未安装，请使用pip install tushare安装")
            return None
        except Exception as e:
            logger.error(f"从Tushare获取数据时发生错误: {e}")
            return None
    
    def _fetch_from_akshare(self, stock_code: str, start_date: str, 
                           end_date: str) -> Optional[StockData]:
        """
        从AKShare获取股票数据
        
        Args:
            stock_code: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            股票数据对象，如果获取失败则返回None
        """
        try:
            import akshare as ak
            
            # 转换股票代码格式
            if stock_code.startswith('sh.') or stock_code.startswith('sz.'):
                ak_code = stock_code[3:]
            else:
                ak_code = stock_code
            
            # 获取股票数据
            df = ak.stock_zh_a_hist(symbol=ak_code, start_date=start_date, end_date=end_date, 
                                   adjust="qfq")  # qfq: 前复权
            
            if df.empty:
                logger.warning(f"AKShare没有返回股票 {stock_code} 的数据")
                return None
            
            # 重命名列
            df = df.rename(columns={
                '日期': 'date',
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume',
                '成交额': 'amount',
                '涨跌幅': 'pctChg',
                '换手率': 'turn'
            })
            
            # 创建StockData对象
            stock_data = StockData(stock_code, df)
            logger.info(f"从AKShare获取股票 {stock_code} 的数据成功，共 {len(df)} 条记录")
            
            return stock_data
            
        except ImportError:
            logger.error("AKShare库未安装，请使用pip install akshare安装")
            return None
        except Exception as e:
            logger.error(f"从AKShare获取数据时发生错误: {e}")
            return None
    
    def _load_from_local(self, stock_code: str) -> Optional[StockData]:
        """
        从本地文件加载股票数据
        
        Args:
            stock_code: 股票代码
            
        Returns:
            股票数据对象，如果文件不存在则返回None
        """
        file_path = os.path.join(self.data_dir, f"{stock_code}.csv")
        if not os.path.exists(file_path):
            return None
        
        try:
            data = pd.read_csv(file_path)
            stock_data = StockData(stock_code, data)
            logger.info(f"从本地加载股票 {stock_code} 的数据成功，共 {len(data)} 条记录")
            return stock_data
        except Exception as e:
            logger.error(f"从本地加载股票 {stock_code} 的数据失败: {e}")
            return None
    
    def _save_to_local(self, stock_data: StockData) -> bool:
        """
        保存股票数据到本地文件
        
        Args:
            stock_data: 股票数据对象
            
        Returns:
            是否保存成功
        """
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            file_path = os.path.join(self.data_dir, f"{stock_data.code}.csv")
            stock_data.data.to_csv(file_path, index=False)
            logger.info(f"保存股票 {stock_data.code} 的数据到本地成功，共 {len(stock_data.data)} 条记录")
            return True
        except Exception as e:
            logger.error(f"保存股票 {stock_data.code} 的数据到本地失败: {e}")
            return False
    
    def get_stock_list(self, market: str = 'A') -> List[str]:
        """
        获取股票列表
        
        Args:
            market: 市场类型，A：A股市场，可选值：A, B, 创业板, 科创板
            
        Returns:
            股票代码列表
        """
        try:
            import baostock as bs
            
            # 登录系统
            lg = bs.login()
            if lg.error_code != '0':
                logger.error(f"BaoStock登录失败: {lg.error_msg}")
                return []
            
            # 获取股票列表
            rs = bs.query_stock_basic(market=market)
            if rs.error_code != '0':
                logger.error(f"BaoStock获取股票列表失败: {rs.error_msg}")
                bs.logout()
                return []
            
            # 处理数据
            stock_list = []
            while (rs.next()):
                row = rs.get_row_data()
                stock_list.append(row[0])  # 股票代码
            
            # 登出系统
            bs.logout()
            
            logger.info(f"获取{market}股市场股票列表成功，共 {len(stock_list)} 只股票")
            return stock_list
            
        except ImportError:
            logger.error("BaoStock库未安装，请使用pip install baostock安装")
            return []
        except Exception as e:
            logger.error(f"获取股票列表时发生错误: {e}")
            return []