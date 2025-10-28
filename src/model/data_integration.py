"""
数据获取模块与模型模块的集成
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Union, Optional
import torch
from torch.utils.data import Dataset, DataLoader

# 导入数据获取模块
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_acquisition.stock_data import StockData
from data_acquisition.macro_data import MacroData
from data_acquisition.data_processor import DataProcessor
from data_acquisition.data_loader import DataLoader as DtDataLoader


class ModelDataset(Dataset):
    """
    模型数据集，用于将数据转换为PyTorch数据集格式
    """
    
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        """
        初始化数据集
        
        Args:
            features: 特征数据，形状为 [n_samples, n_features]
            targets: 目标数据，形状为 [n_samples, n_targets]
        """
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        
    def __len__(self) -> int:
        """
        返回数据集长度
        """
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取数据集中的一项
        
        Args:
            idx: 索引
            
        Returns:
            特征和目标
        """
        return self.features[idx], self.targets[idx]


class DataIntegration:
    """
    数据获取模块与模型模块的集成
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化数据集成
        
        Args:
            config: 配置信息
        """
        self.config = config
        
        # 数据处理器
        self.data_processor = DataProcessor(config)
        
        # 数据加载器
        self.data_loader = DtDataLoader(config)
        
        # 股票数据
        self.stock_data = StockData(config)
        
        # 宏观数据
        self.macro_data = MacroData(config)
        
        # 数据缓存
        self.data_cache = {}
        
    def prepare_data_for_model(self, model_type: str, codes: List[str], 
                              start_date: str, end_date: str, 
                              train_ratio: float = 0.7, val_ratio: float = 0.15,
                              lookback_window: int = 60) -> Dict[str, Any]:
        """
        为模型准备数据
        
        Args:
            model_type: 模型类型，如 'trading_model', 'itransformer'
            codes: 股票代码列表
            start_date: 开始日期
            end_date: 结束日期
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            lookback_window: 回看窗口大小
            
        Returns:
            准备好的数据
        """
        # 获取股票数据
        stock_data_dict = {}
        for code in codes:
            stock_data_dict[code] = self.stock_data.get_stock_data(code, start_date, end_date)
        
        # 获取宏观数据
        macro_data_dict = self.macro_data.get_macro_data(start_date, end_date)
        
        # 合并数据
        merged_data = self.data_processor.merge_data(stock_data_dict, macro_data_dict)
        
        # 根据模型类型准备数据
        if model_type == 'itransformer':
            # 为iTransformer模型准备数据
            processed_data = self.data_processor.prepare_itransformer_data(
                merged_data, lookback_window=lookback_window
            )
        else:
            # 为一般交易模型准备数据
            processed_data = self.data_processor.prepare_time_series(
                merged_data, lookback_window=lookback_window
            )
        
        # 分割数据集
        data_length = len(processed_data['features'])
        train_size = int(data_length * train_ratio)
        val_size = int(data_length * val_ratio)
        test_size = data_length - train_size - val_size
        
        # 训练集
        train_features = processed_data['features'][:train_size]
        train_targets = processed_data['targets'][:train_size]
        
        # 验证集
        val_features = processed_data['features'][train_size:train_size+val_size]
        val_targets = processed_data['targets'][train_size:train_size+val_size]
        
        # 测试集
        test_features = processed_data['features'][train_size+val_size:]
        test_targets = processed_data['targets'][train_size+val_size:]
        
        # 创建PyTorch数据集
        train_dataset = ModelDataset(train_features, train_targets)
        val_dataset = ModelDataset(val_features, val_targets)
        test_dataset = ModelDataset(test_features, test_targets)
        
        # 创建数据加载器
        batch_size = self.config.get('batch_size', 32)
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_dataloader = DataLoader(val_dataset, batch_size=batch_size)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size)
        
        # 返回数据
        return {
            'train_dataloader': train_dataloader,
            'val_dataloader': val_dataloader,
            'test_dataloader': test_dataloader,
            'feature_dim': processed_data['features'].shape[1],
            'target_dim': processed_data['targets'].shape[1],
            'train_dataset': train_dataset,
            'val_dataset': val_dataset,
            'test_dataset': test_dataset,
            'data_processor': self.data_processor,
            'merged_data': merged_data,
            'processed_data': processed_data
        }
    
    def prepare_environment_data(self, codes: List[str], start_date: str, end_date: str) -> Dict[str, Any]:
        """
        为交易环境准备数据
        
        Args:
            codes: 股票代码列表
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            准备好的数据
        """
        # 获取股票数据
        stock_data_dict = {}
        for code in codes:
            stock_data_dict[code] = self.stock_data.get_stock_data(code, start_date, end_date)
        
        # 获取宏观数据
        macro_data_dict = self.macro_data.get_macro_data(start_date, end_date)
        
        # 合并数据
        merged_data = self.data_processor.merge_data(stock_data_dict, macro_data_dict)
        
        # 计算技术指标
        for code in codes:
            if code in merged_data:
                # 计算移动平均线
                merged_data[code]['ma5'] = merged_data[code]['close'].rolling(window=5).mean()
                merged_data[code]['ma10'] = merged_data[code]['close'].rolling(window=10).mean()
                merged_data[code]['ma20'] = merged_data[code]['close'].rolling(window=20).mean()
                merged_data[code]['ma60'] = merged_data[code]['close'].rolling(window=60).mean()
                
                # 计算RSI
                delta = merged_data[code]['close'].diff()
                gain = delta.where(delta > 0, 0)
                loss = -delta.where(delta < 0, 0)
                avg_gain = gain.rolling(window=14).mean()
                avg_loss = loss.rolling(window=14).mean()
                rs = avg_gain / avg_loss
                merged_data[code]['rsi'] = 100 - (100 / (1 + rs))
                
                # 计算收益率
                merged_data[code]['returns'] = merged_data[code]['close'].pct_change()
                
                # 计算波动率
                merged_data[code]['volatility'] = merged_data[code]['returns'].rolling(window=20).std()
                
                # 填充缺失值
                merged_data[code] = merged_data[code].fillna(method='ffill').fillna(method='bfill')
        
        # 返回数据
        return {
            'merged_data': merged_data,
            'stock_data': stock_data_dict,
            'macro_data': macro_data_dict,
            'dates': merged_data[codes[0]].index if codes and codes[0] in merged_data else []
        }
    
    def save_processed_data(self, data: Dict[str, Any], path: str) -> None:
        """
        保存处理后的数据
        
        Args:
            data: 处理后的数据
            path: 保存路径
        """
        self.data_loader.save_data(data, path)
    
    def load_processed_data(self, path: str) -> Dict[str, Any]:
        """
        加载处理后的数据
        
        Args:
            path: 加载路径
            
        Returns:
            加载的数据
        """
        return self.data_loader.load_data(path)
    
    def get_latest_market_data(self, codes: List[str]) -> Dict[str, Dict[str, float]]:
        """
        获取最新的市场数据
        
        Args:
            codes: 股票代码列表
            
        Returns:
            最新的市场数据
        """
        # 获取最新的股票数据
        latest_data = {}
        
        for code in codes:
            # 获取最新的股票数据
            stock_data = self.stock_data.get_latest_stock_data(code)
            
            if stock_data is not None:
                latest_data[code] = {
                    'open': stock_data['open'],
                    'high': stock_data['high'],
                    'low': stock_data['low'],
                    'close': stock_data['close'],
                    'volume': stock_data['volume'],
                    'date': stock_data['date']
                }
                
                # 计算技术指标
                # 这里简化处理，实际应用中需要获取历史数据计算
                latest_data[code]['ma5'] = stock_data.get('ma5', stock_data['close'])
                latest_data[code]['ma10'] = stock_data.get('ma10', stock_data['close'])
                latest_data[code]['ma20'] = stock_data.get('ma20', stock_data['close'])
                latest_data[code]['ma60'] = stock_data.get('ma60', stock_data['close'])
                latest_data[code]['rsi'] = stock_data.get('rsi', 50)
                latest_data[code]['returns'] = stock_data.get('returns', 0)
                latest_data[code]['volatility'] = stock_data.get('volatility', 0)
        
        # 获取最新的宏观数据
        macro_data = self.macro_data.get_latest_macro_data()
        
        if macro_data is not None:
            for key, value in macro_data.items():
                latest_data[f'macro_{key}'] = value
        
        return latest_data