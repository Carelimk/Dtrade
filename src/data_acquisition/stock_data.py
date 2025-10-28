"""
股票数据结构模块

该模块定义了股票数据的基本结构和操作方法。
"""

from typing import Dict, List, Optional, Union, Any
import pandas as pd
import numpy as np
from datetime import datetime
import os
import logging

logger = logging.getLogger(__name__)

class StockData:
    """
    股票数据类，用于存储和处理单个股票的数据
    """
    
    def __init__(self, symbol: str, data: Optional[pd.DataFrame] = None):
        """
        初始化股票数据对象
        
        Args:
            symbol: 股票代码
            data: 股票数据DataFrame，包含OHLCV等信息
        """
        self.symbol = symbol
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
    def prices(self) -> Dict[str, np.ndarray]:
        """获取价格数据（开盘价、收盘价、最高价、最低价）"""
        result = {}
        for col in ['open', 'close', 'high', 'low']:
            if col in self.data.columns:
                result[col] = self.data[col].values
        return result
    
    @property
    def volumes(self) -> np.ndarray:
        """获取交易量数据"""
        if 'volume' in self.data.columns:
            return self.data['volume'].values
        return np.array([])
    
    def get_returns(self, period: int = 1) -> np.ndarray:
        """
        计算收益率
        
        Args:
            period: 计算周期，默认为1（日收益率）
            
        Returns:
            收益率数组
        """
        if 'close' not in self.data.columns or len(self.data) <= period:
            return np.array([])
        
        prices = self.data['close'].values
        returns = np.zeros(len(prices) - period)
        for i in range(len(returns)):
            returns[i] = (prices[i + period] / prices[i]) - 1
        
        return returns
    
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
        file_path = os.path.join(directory, f"{self.symbol}.csv")
        self.data.to_csv(file_path, index=False)
        logger.info(f"股票 {self.symbol} 数据已保存到 {file_path}")
        return file_path
    
    @classmethod
    def load(cls, symbol: str, file_path: str) -> 'StockData':
        """
        从CSV文件加载数据
        
        Args:
            symbol: 股票代码
            file_path: 文件路径
            
        Returns:
            加载的StockData对象
        """
        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            return cls(symbol)
        
        try:
            data = pd.read_csv(file_path)
            logger.info(f"从 {file_path} 加载股票 {symbol} 数据")
            return cls(symbol, data)
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            return cls(symbol)


class MarketData:
    """
    市场数据类，用于管理多个股票的数据
    """
    
    def __init__(self):
        """初始化市场数据对象"""
        self.stocks: Dict[str, StockData] = {}
    
    def add_stock(self, stock: StockData) -> None:
        """
        添加股票数据
        
        Args:
            stock: 股票数据对象
        """
        self.stocks[stock.symbol] = stock
    
    def get_stock(self, symbol: str) -> Optional[StockData]:
        """
        获取指定股票的数据
        
        Args:
            symbol: 股票代码
            
        Returns:
            股票数据对象，如果不存在则返回None
        """
        return self.stocks.get(symbol)
    
    def get_all_symbols(self) -> List[str]:
        """获取所有股票代码"""
        return list(self.stocks.keys())
    
    def get_aligned_data(self, symbols: Optional[List[str]] = None, 
                        columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        获取对齐的多股票数据
        
        Args:
            symbols: 要包含的股票代码列表，如果为None则包含所有股票
            columns: 要包含的数据列，如果为None则包含所有列
            
        Returns:
            对齐后的多股票数据
        """
        if not self.stocks:
            return pd.DataFrame()
        
        # 确定要处理的股票
        if symbols is None:
            symbols = self.get_all_symbols()
        else:
            # 过滤掉不存在的股票
            symbols = [s for s in symbols if s in self.stocks]
        
        if not symbols:
            return pd.DataFrame()
        
        # 收集所有日期
        all_dates = set()
        for symbol in symbols:
            all_dates.update(self.stocks[symbol].dates)
        
        all_dates = sorted(all_dates)
        if not all_dates:
            return pd.DataFrame()
        
        # 创建结果DataFrame
        result = pd.DataFrame({'date': all_dates})
        
        # 添加每只股票的数据
        for symbol in symbols:
            stock_data = self.stocks[symbol].data
            
            # 确定要包含的列
            stock_columns = stock_data.columns if columns is None else [c for c in columns if c in stock_data.columns]
            stock_columns = [c for c in stock_columns if c != 'date']  # 排除日期列
            
            if not stock_columns:
                continue
            
            # 重命名列，添加股票代码前缀
            renamed_columns = {col: f"{symbol}_{col}" for col in stock_columns}
            
            # 合并数据
            stock_data_subset = stock_data[['date'] + stock_columns].rename(columns=renamed_columns)
            result = pd.merge(result, stock_data_subset, on='date', how='left')
        
        return result.sort_values('date').reset_index(drop=True)
    
    def save_all(self, directory: str) -> None:
        """
        保存所有股票数据
        
        Args:
            directory: 保存目录
        """
        os.makedirs(directory, exist_ok=True)
        for symbol, stock in self.stocks.items():
            stock.save(directory)
        
        # 保存股票列表
        symbols_file = os.path.join(directory, "symbols.txt")
        with open(symbols_file, 'w') as f:
            for symbol in self.get_all_symbols():
                f.write(f"{symbol}\n")
        
        logger.info(f"所有股票数据已保存到 {directory}")
    
    @classmethod
    def load_all(cls, directory: str) -> 'MarketData':
        """
        加载所有股票数据
        
        Args:
            directory: 数据目录
            
        Returns:
            加载的MarketData对象
        """
        market_data = cls()
        
        # 检查目录是否存在
        if not os.path.exists(directory):
            logger.error(f"目录不存在: {directory}")
            return market_data
        
        # 检查是否有股票列表文件
        symbols_file = os.path.join(directory, "symbols.txt")
        if os.path.exists(symbols_file):
            with open(symbols_file, 'r') as f:
                symbols = [line.strip() for line in f.readlines()]
        else:
            # 如果没有股票列表文件，则查找所有CSV文件
            symbols = [os.path.splitext(f)[0] for f in os.listdir(directory) if f.endswith('.csv') and f != "symbols.csv"]
        
        # 加载每只股票的数据
        for symbol in symbols:
            file_path = os.path.join(directory, f"{symbol}.csv")
            if os.path.exists(file_path):
                stock = StockData.load(symbol, file_path)
                market_data.add_stock(stock)
        
        logger.info(f"从 {directory} 加载了 {len(market_data.stocks)} 只股票的数据")
        return market_data