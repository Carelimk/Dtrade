"""
数据获取模块的单元测试
"""

import os
import sys
import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import shutil
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_acquisition.stock_data import StockData, MarketData
from src.data_acquisition.market_data import MacroIndicator, MacroData
from src.data_acquisition.data_processor import DataProcessor
from src.data_acquisition.data_loader import DataLoader

class TestStockData(unittest.TestCase):
    """测试StockData类"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 创建测试数据
        dates = pd.date_range(start='2020-01-01', end='2020-01-10')
        data = {
            'date': dates,
            'open': np.random.rand(len(dates)) * 100,
            'high': np.random.rand(len(dates)) * 100,
            'low': np.random.rand(len(dates)) * 100,
            'close': np.random.rand(len(dates)) * 100,
            'volume': np.random.rand(len(dates)) * 1000000
        }
        self.test_df = pd.DataFrame(data)
        self.stock_data = StockData('000001.SZ', self.test_df)
    
    def test_init(self):
        """测试初始化"""
        self.assertEqual(self.stock_data.code, '000001.SZ')
        self.assertFalse(self.stock_data.data.empty)
        self.assertEqual(len(self.stock_data.data), 10)
    
    def test_get_dates(self):
        """测试获取日期"""
        dates = self.stock_data.get_dates()
        self.assertEqual(len(dates), 10)
        self.assertTrue(isinstance(dates[0], pd.Timestamp))
    
    def test_get_prices(self):
        """测试获取价格"""
        prices = self.stock_data.get_prices()
        self.assertEqual(len(prices), 10)
        self.assertTrue(isinstance(prices[0], float))
    
    def test_get_returns(self):
        """测试获取收益率"""
        returns = self.stock_data.get_returns()
        self.assertEqual(len(returns), 9)  # 收益率比原始数据少一个
    
    def test_get_date_range(self):
        """测试获取日期范围"""
        start_date, end_date = self.stock_data.get_date_range()
        self.assertEqual(start_date, pd.Timestamp('2020-01-01'))
        self.assertEqual(end_date, pd.Timestamp('2020-01-10'))


class TestMarketData(unittest.TestCase):
    """测试MarketData类"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 创建测试数据
        dates = pd.date_range(start='2020-01-01', end='2020-01-10')
        
        # 股票1
        data1 = {
            'date': dates,
            'open': np.random.rand(len(dates)) * 100,
            'high': np.random.rand(len(dates)) * 100,
            'low': np.random.rand(len(dates)) * 100,
            'close': np.random.rand(len(dates)) * 100,
            'volume': np.random.rand(len(dates)) * 1000000
        }
        self.stock_data1 = StockData('000001.SZ', pd.DataFrame(data1))
        
        # 股票2
        data2 = {
            'date': dates,
            'open': np.random.rand(len(dates)) * 100,
            'high': np.random.rand(len(dates)) * 100,
            'low': np.random.rand(len(dates)) * 100,
            'close': np.random.rand(len(dates)) * 100,
            'volume': np.random.rand(len(dates)) * 1000000
        }
        self.stock_data2 = StockData('000002.SZ', pd.DataFrame(data2))
        
        # 创建MarketData对象
        self.market_data = MarketData()
        self.market_data.add_stock(self.stock_data1)
        self.market_data.add_stock(self.stock_data2)
    
    def test_init(self):
        """测试初始化"""
        self.assertEqual(len(self.market_data.stocks), 2)
        self.assertTrue('000001.SZ' in self.market_data.stocks)
        self.assertTrue('000002.SZ' in self.market_data.stocks)
    
    def test_get_stock(self):
        """测试获取股票"""
        stock = self.market_data.get_stock('000001.SZ')
        self.assertEqual(stock.code, '000001.SZ')
        self.assertFalse(stock.data.empty)
    
    def test_get_all_stocks(self):
        """测试获取所有股票"""
        stocks = self.market_data.get_all_stocks()
        self.assertEqual(len(stocks), 2)
        self.assertTrue(isinstance(stocks['000001.SZ'], StockData))
    
    def test_get_aligned_prices(self):
        """测试获取对齐的价格"""
        prices_df = self.market_data.get_aligned_prices()
        self.assertEqual(len(prices_df), 10)
        self.assertTrue('000001.SZ' in prices_df.columns)
        self.assertTrue('000002.SZ' in prices_df.columns)


class TestMacroData(unittest.TestCase):
    """测试MacroData类"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 创建测试数据
        dates = pd.date_range(start='2020-01-01', end='2020-01-10')
        
        # 指标1
        data1 = {
            'date': dates,
            'value': np.random.rand(len(dates)) * 100
        }
        self.indicator1 = MacroIndicator('gdp', pd.DataFrame(data1))
        
        # 指标2
        data2 = {
            'date': dates,
            'value': np.random.rand(len(dates)) * 100
        }
        self.indicator2 = MacroIndicator('cpi', pd.DataFrame(data2))
        
        # 创建MacroData对象
        self.macro_data = MacroData()
        self.macro_data.add_indicator(self.indicator1)
        self.macro_data.add_indicator(self.indicator2)
    
    def test_init(self):
        """测试初始化"""
        self.assertEqual(len(self.macro_data.indicators), 2)
        self.assertTrue('gdp' in self.macro_data.indicators)
        self.assertTrue('cpi' in self.macro_data.indicators)
    
    def test_get_indicator(self):
        """测试获取指标"""
        indicator = self.macro_data.get_indicator('gdp')
        self.assertEqual(indicator.name, 'gdp')
        self.assertFalse(indicator.data.empty)
    
    def test_get_all_indicators(self):
        """测试获取所有指标"""
        indicators = self.macro_data.get_all_indicators()
        self.assertEqual(len(indicators), 2)
        self.assertTrue(isinstance(indicators['gdp'], MacroIndicator))
    
    def test_get_aligned_data(self):
        """测试获取对齐的数据"""
        aligned_df = self.macro_data.get_aligned_data()
        self.assertEqual(len(aligned_df), 10)
        self.assertTrue('gdp' in aligned_df.columns)
        self.assertTrue('cpi' in aligned_df.columns)


class TestDataProcessor(unittest.TestCase):
    """测试DataProcessor类"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 创建测试目录
        self.test_dir = 'test_data'
        os.makedirs(os.path.join(self.test_dir, 'processed'), exist_ok=True)
        
        # 创建测试数据
        dates = pd.date_range(start='2020-01-01', end='2020-01-31')
        
        # 股票数据
        stock_data = {
            'date': dates,
            'open': np.random.rand(len(dates)) * 100,
            'high': np.random.rand(len(dates)) * 100,
            'low': np.random.rand(len(dates)) * 100,
            'close': np.random.rand(len(dates)) * 100,
            'volume': np.random.rand(len(dates)) * 1000000
        }
        self.stock_df = pd.DataFrame(stock_data)
        self.stock_data = StockData('000001.SZ', self.stock_df)
        
        # 宏观数据
        macro_data = {
            'date': dates,
            'gdp': np.random.rand(len(dates)) * 100,
            'cpi': np.random.rand(len(dates)) * 10
        }
        self.macro_df = pd.DataFrame(macro_data)
        
        # 创建处理器
        self.processor = DataProcessor()
    
    def tearDown(self):
        """测试后的清理工作"""
        # 删除测试目录
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
    
    def test_process_stock_data(self):
        """测试处理股票数据"""
        processed_df = self.processor.process_stock_data(self.stock_data)
        self.assertFalse(processed_df.empty)
        self.assertTrue('ma5' in processed_df.columns)
        self.assertTrue('rsi' in processed_df.columns)
        self.assertTrue('daily_return' in processed_df.columns)
    
    def test_normalize_data(self):
        """测试归一化数据"""
        normalized_df, norm_params = self.processor.normalize_data(self.stock_df)
        self.assertFalse(normalized_df.empty)
        self.assertTrue(len(norm_params) > 0)
        
        # 检查归一化后的值是否在[-1, 1]范围内
        for col in normalized_df.select_dtypes(include=['number']).columns:
            if col not in ['date']:
                self.assertTrue(normalized_df[col].min() >= -1)
                self.assertTrue(normalized_df[col].max() <= 1)
    
    def test_prepare_sequences(self):
        """测试准备序列"""
        X, y = self.processor.prepare_sequences(self.stock_df, sequence_length=5, prediction_horizon=1)
        self.assertTrue(len(X) > 0)
        self.assertTrue(len(y) > 0)
        self.assertEqual(X.shape[1], 5)  # 序列长度
        self.assertEqual(X.shape[2], len(self.stock_df.select_dtypes(include=['number']).columns))  # 特征数量
    
    def test_prepare_itransformer_data(self):
        """测试准备iTransformer数据"""
        itransformer_data = self.processor.prepare_itransformer_data(self.stock_df, sequence_length=5, prediction_horizon=1)
        self.assertTrue('train' in itransformer_data)
        self.assertTrue('test' in itransformer_data)
        self.assertTrue('feature_cols' in itransformer_data)
        self.assertTrue('target_col' in itransformer_data)
        
        # 检查训练集和测试集
        self.assertTrue(len(itransformer_data['train']['X']) > 0)
        self.assertTrue(len(itransformer_data['train']['y']) > 0)
        self.assertTrue(len(itransformer_data['test']['X']) > 0)
        self.assertTrue(len(itransformer_data['test']['y']) > 0)


class TestDataLoader(unittest.TestCase):
    """测试DataLoader类"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 创建测试目录
        self.test_dir = 'test_data'
        os.makedirs(os.path.join(self.test_dir, 'stock'), exist_ok=True)
        os.makedirs(os.path.join(self.test_dir, 'macro'), exist_ok=True)
        os.makedirs(os.path.join(self.test_dir, 'processed'), exist_ok=True)
        
        # 创建测试配置
        self.config = {
            'data_dir': self.test_dir,
            'stock_data_dir': os.path.join(self.test_dir, 'stock'),
            'macro_data_dir': os.path.join(self.test_dir, 'macro'),
            'processed_dir': os.path.join(self.test_dir, 'processed'),
            'default_start_date': '2020-01-01',
            'default_end_date': '2020-01-31'
        }
        
        # 创建测试数据
        dates = pd.date_range(start='2020-01-01', end='2020-01-31')
        
        # 股票数据
        stock_data = {
            'date': dates,
            'open': np.random.rand(len(dates)) * 100,
            'high': np.random.rand(len(dates)) * 100,
            'low': np.random.rand(len(dates)) * 100,
            'close': np.random.rand(len(dates)) * 100,
            'volume': np.random.rand(len(dates)) * 1000000
        }
        self.stock_df = pd.DataFrame(stock_data)
        
        # 保存测试数据
        self.stock_df.to_csv(os.path.join(self.test_dir, 'stock', '000001.SZ.csv'), index=False)
        
        # 宏观数据
        macro_data = {
            'date': dates,
            'value': np.random.rand(len(dates)) * 100
        }
        self.macro_df = pd.DataFrame(macro_data)
        
        # 保存测试数据
        self.macro_df.to_csv(os.path.join(self.test_dir, 'macro', 'gdp.csv'), index=False)
        
        # 创建加载器
        # 注意：这里我们不能直接使用DataLoader，因为它会尝试从真实的数据源获取数据
        # 我们需要模拟DataLoader的行为
        # self.loader = DataLoader()
    
    def tearDown(self):
        """测试后的清理工作"""
        # 删除测试目录
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
    
    def test_save_and_load_processed_data(self):
        """测试保存和加载处理后的数据"""
        # 创建处理器
        processor = DataProcessor()
        
        # 准备测试数据
        test_data = {
            'train': {
                'X': np.random.rand(10, 5, 5),
                'y': np.random.rand(10)
            },
            'test': {
                'X': np.random.rand(5, 5, 5),
                'y': np.random.rand(5)
            }
        }
        
        # 保存数据
        file_path = processor.save_processed_data(test_data, 'test_data.pkl')
        self.assertTrue(os.path.exists(file_path))
        
        # 加载数据
        loaded_data = processor.load_processed_data('test_data.pkl')
        self.assertTrue('train' in loaded_data)
        self.assertTrue('test' in loaded_data)
        self.assertTrue(np.array_equal(test_data['train']['X'], loaded_data['train']['X']))
        self.assertTrue(np.array_equal(test_data['train']['y'], loaded_data['train']['y']))


if __name__ == '__main__':
    unittest.main()