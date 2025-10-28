"""
数据处理和格式转换模块

该模块提供数据处理、格式转换和为模型准备数据的功能。
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
import logging
from typing import Dict, List, Optional, Union, Any, Tuple
from pathlib import Path
import pickle

from .stock_data import StockData, MarketData
from .market_data import MacroIndicator, MacroData

logger = logging.getLogger(__name__)

class DataProcessor:
    """数据处理类，用于处理和转换数据"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化数据处理器
        
        Args:
            config_path: 配置文件路径，如果为None则使用默认配置
        """
        self.config = self._load_config(config_path)
        self.processed_dir = self.config.get('processed_dir', 'data/processed')
        
        # 确保数据目录存在
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            配置字典
        """
        import yaml
        
        default_config = {
            'processed_dir': 'data/processed',
            'normalization': {
                'method': 'minmax',  # 可选: minmax, zscore, robust
                'feature_range': (-1, 1)
            },
            'missing_values': {
                'method': 'ffill',  # 可选: ffill, bfill, interpolate, drop, zero
                'limit': 5
            },
            'sequence_length': 60,  # 时间序列长度
            'prediction_horizon': 5,  # 预测时间范围
            'train_test_split': 0.8,  # 训练集比例
            'features': {
                'stock': ['open', 'high', 'low', 'close', 'volume'],
                'technical': ['ma5', 'ma10', 'ma20', 'rsi', 'macd'],
                'macro': ['cn_gdp', 'cn_cpi', 'cn_interest_rate']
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
    
    def process_stock_data(self, stock_data: StockData) -> pd.DataFrame:
        """
        处理单个股票数据
        
        Args:
            stock_data: 股票数据对象
            
        Returns:
            处理后的DataFrame
        """
        if stock_data.data.empty:
            logger.warning(f"股票 {stock_data.code} 的数据为空")
            return pd.DataFrame()
        
        # 复制数据以避免修改原始数据
        df = stock_data.data.copy()
        
        # 确保日期列为datetime类型
        df['date'] = pd.to_datetime(df['date'])
        
        # 处理缺失值
        df = self._handle_missing_values(df)
        
        # 计算技术指标
        df = self._calculate_technical_indicators(df)
        
        # 计算收益率
        df = self._calculate_returns(df)
        
        # 按日期排序
        df = df.sort_values('date').reset_index(drop=True)
        
        return df
    
    def process_market_data(self, market_data: MarketData) -> Dict[str, pd.DataFrame]:
        """
        处理市场数据（多个股票）
        
        Args:
            market_data: 市场数据对象
            
        Returns:
            处理后的DataFrame字典，键为股票代码
        """
        result = {}
        
        for code, stock_data in market_data.stocks.items():
            processed_df = self.process_stock_data(stock_data)
            if not processed_df.empty:
                result[code] = processed_df
        
        return result
    
    def process_macro_data(self, macro_data: MacroData) -> pd.DataFrame:
        """
        处理宏观经济数据
        
        Args:
            macro_data: 宏观经济数据对象
            
        Returns:
            处理后的DataFrame
        """
        # 获取对齐的数据
        df = macro_data.get_aligned_data()
        
        if df.empty:
            logger.warning("宏观经济数据为空")
            return pd.DataFrame()
        
        # 确保日期列为datetime类型
        df['date'] = pd.to_datetime(df['date'])
        
        # 处理缺失值
        df = self._handle_missing_values(df)
        
        # 按日期排序
        df = df.sort_values('date').reset_index(drop=True)
        
        return df
    
    def merge_stock_and_macro(self, stock_df: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        """
        合并股票数据和宏观经济数据
        
        Args:
            stock_df: 处理后的股票数据
            macro_df: 处理后的宏观经济数据
            
        Returns:
            合并后的DataFrame
        """
        if stock_df.empty or macro_df.empty:
            logger.warning("股票数据或宏观经济数据为空，无法合并")
            return stock_df if not stock_df.empty else pd.DataFrame()
        
        # 确保日期列为datetime类型
        stock_df['date'] = pd.to_datetime(stock_df['date'])
        macro_df['date'] = pd.to_datetime(macro_df['date'])
        
        # 合并数据
        merged_df = pd.merge(stock_df, macro_df, on='date', how='left')
        
        # 处理缺失值
        merged_df = self._handle_missing_values(merged_df)
        
        # 按日期排序
        merged_df = merged_df.sort_values('date').reset_index(drop=True)
        
        return merged_df
    
    def normalize_data(self, df: pd.DataFrame, exclude_cols: List[str] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        归一化数据
        
        Args:
            df: 要归一化的DataFrame
            exclude_cols: 不需要归一化的列名列表
            
        Returns:
            归一化后的DataFrame和归一化参数字典
        """
        if df.empty:
            return df, {}
        
        if exclude_cols is None:
            exclude_cols = ['date', 'code']
        
        # 复制数据以避免修改原始数据
        normalized_df = df.copy()
        
        # 获取需要归一化的列
        numeric_cols = df.select_dtypes(include=['number']).columns
        cols_to_normalize = [col for col in numeric_cols if col not in exclude_cols]
        
        # 归一化参数
        norm_params = {}
        
        # 根据配置选择归一化方法
        method = self.config.get('normalization', {}).get('method', 'minmax')
        
        if method == 'minmax':
            # Min-Max归一化
            feature_range = self.config.get('normalization', {}).get('feature_range', (-1, 1))
            for col in cols_to_normalize:
                min_val = df[col].min()
                max_val = df[col].max()
                
                # 避免除以零
                if max_val == min_val:
                    normalized_df[col] = 0
                    norm_params[col] = {'min': min_val, 'max': max_val, 'range': feature_range}
                    continue
                
                # 归一化公式: (x - min) / (max - min) * (range[1] - range[0]) + range[0]
                normalized_df[col] = (df[col] - min_val) / (max_val - min_val) * (feature_range[1] - feature_range[0]) + feature_range[0]
                norm_params[col] = {'min': min_val, 'max': max_val, 'range': feature_range}
        
        elif method == 'zscore':
            # Z-Score归一化
            for col in cols_to_normalize:
                mean_val = df[col].mean()
                std_val = df[col].std()
                
                # 避免除以零
                if std_val == 0:
                    normalized_df[col] = 0
                    norm_params[col] = {'mean': mean_val, 'std': std_val}
                    continue
                
                # 归一化公式: (x - mean) / std
                normalized_df[col] = (df[col] - mean_val) / std_val
                norm_params[col] = {'mean': mean_val, 'std': std_val}
        
        elif method == 'robust':
            # 稳健归一化（基于分位数）
            for col in cols_to_normalize:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                
                # 避免除以零
                if iqr == 0:
                    normalized_df[col] = 0
                    norm_params[col] = {'q1': q1, 'q3': q3, 'iqr': iqr}
                    continue
                
                # 归一化公式: (x - q1) / iqr
                normalized_df[col] = (df[col] - q1) / iqr
                norm_params[col] = {'q1': q1, 'q3': q3, 'iqr': iqr}
        
        return normalized_df, norm_params
    
    def denormalize_data(self, df: pd.DataFrame, norm_params: Dict, cols: List[str] = None) -> pd.DataFrame:
        """
        反归一化数据
        
        Args:
            df: 要反归一化的DataFrame
            norm_params: 归一化参数字典
            cols: 需要反归一化的列名列表，如果为None则反归一化所有可能的列
            
        Returns:
            反归一化后的DataFrame
        """
        if df.empty or not norm_params:
            return df
        
        # 复制数据以避免修改原始数据
        denormalized_df = df.copy()
        
        # 确定需要反归一化的列
        if cols is None:
            cols = [col for col in df.columns if col in norm_params]
        else:
            cols = [col for col in cols if col in df.columns and col in norm_params]
        
        # 根据归一化方法进行反归一化
        for col in cols:
            params = norm_params[col]
            
            if 'min' in params and 'max' in params:
                # Min-Max反归一化
                feature_range = params.get('range', (-1, 1))
                min_val = params['min']
                max_val = params['max']
                
                # 反归一化公式: (x - range[0]) / (range[1] - range[0]) * (max - min) + min
                denormalized_df[col] = (df[col] - feature_range[0]) / (feature_range[1] - feature_range[0]) * (max_val - min_val) + min_val
            
            elif 'mean' in params and 'std' in params:
                # Z-Score反归一化
                mean_val = params['mean']
                std_val = params['std']
                
                # 反归一化公式: x * std + mean
                denormalized_df[col] = df[col] * std_val + mean_val
            
            elif 'q1' in params and 'iqr' in params:
                # 稳健反归一化
                q1 = params['q1']
                iqr = params['iqr']
                
                # 反归一化公式: x * iqr + q1
                denormalized_df[col] = df[col] * iqr + q1
        
        return denormalized_df
    
    def prepare_sequences(self, df: pd.DataFrame, sequence_length: int = None, 
                         prediction_horizon: int = None, target_col: str = 'close',
                         feature_cols: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备时间序列数据
        
        Args:
            df: 处理后的DataFrame
            sequence_length: 序列长度，如果为None则使用配置中的值
            prediction_horizon: 预测时间范围，如果为None则使用配置中的值
            target_col: 目标列名
            feature_cols: 特征列名列表，如果为None则使用所有数值列
            
        Returns:
            特征序列和目标值的元组
        """
        if df.empty:
            return np.array([]), np.array([])
        
        # 使用配置中的默认值
        if sequence_length is None:
            sequence_length = self.config.get('sequence_length', 60)
        
        if prediction_horizon is None:
            prediction_horizon = self.config.get('prediction_horizon', 5)
        
        # 确定特征列
        if feature_cols is None:
            # 使用配置中指定的特征
            stock_features = self.config.get('features', {}).get('stock', [])
            technical_features = self.config.get('features', {}).get('technical', [])
            macro_features = self.config.get('features', {}).get('macro', [])
            
            # 合并所有特征
            feature_cols = []
            for feature_list in [stock_features, technical_features, macro_features]:
                feature_cols.extend([col for col in feature_list if col in df.columns])
            
            # 如果没有找到任何特征，则使用所有数值列
            if not feature_cols:
                feature_cols = df.select_dtypes(include=['number']).columns.tolist()
                # 排除日期列
                feature_cols = [col for col in feature_cols if col != 'date']
        
        # 确保目标列在特征列中
        if target_col not in feature_cols:
            feature_cols.append(target_col)
        
        # 提取特征数据
        data = df[feature_cols].values
        
        # 创建序列
        X, y = [], []
        
        for i in range(len(data) - sequence_length - prediction_horizon + 1):
            # 特征序列
            X.append(data[i:i+sequence_length])
            
            # 目标值（未来prediction_horizon天后的目标列值）
            target_idx = feature_cols.index(target_col)
            y.append(data[i+sequence_length+prediction_horizon-1, target_idx])
        
        return np.array(X), np.array(y)
    
    def prepare_itransformer_data(self, df: pd.DataFrame, sequence_length: int = None,
                                prediction_horizon: int = None, target_col: str = 'close',
                                feature_cols: List[str] = None) -> Dict:
        """
        为iTransformer模型准备数据
        
        Args:
            df: 处理后的DataFrame
            sequence_length: 序列长度，如果为None则使用配置中的值
            prediction_horizon: 预测时间范围，如果为None则使用配置中的值
            target_col: 目标列名
            feature_cols: 特征列名列表，如果为None则使用所有数值列
            
        Returns:
            包含训练和测试数据的字典
        """
        if df.empty:
            return {'train': {}, 'test': {}, 'feature_cols': []}
        
        # 准备序列数据
        X, y = self.prepare_sequences(df, sequence_length, prediction_horizon, target_col, feature_cols)
        
        if len(X) == 0 or len(y) == 0:
            return {'train': {}, 'test': {}, 'feature_cols': []}
        
        # 确定特征列
        if feature_cols is None:
            # 使用配置中指定的特征
            stock_features = self.config.get('features', {}).get('stock', [])
            technical_features = self.config.get('features', {}).get('technical', [])
            macro_features = self.config.get('features', {}).get('macro', [])
            
            # 合并所有特征
            feature_cols = []
            for feature_list in [stock_features, technical_features, macro_features]:
                feature_cols.extend([col for col in feature_list if col in df.columns])
            
            # 如果没有找到任何特征，则使用所有数值列
            if not feature_cols:
                feature_cols = df.select_dtypes(include=['number']).columns.tolist()
                # 排除日期列
                feature_cols = [col for col in feature_cols if col != 'date']
        
        # 划分训练集和测试集
        train_ratio = self.config.get('train_test_split', 0.8)
        train_size = int(len(X) * train_ratio)
        
        X_train, y_train = X[:train_size], y[:train_size]
        X_test, y_test = X[train_size:], y[train_size:]
        
        # 重塑数据以适应iTransformer模型
        # iTransformer期望的输入形状为 [batch_size, sequence_length, num_features]
        # 我们已经有了这种形状，所以不需要额外的重塑
        
        # 准备日期信息（用于可视化和评估）
        dates = df['date'].values
        train_dates = dates[sequence_length:sequence_length+train_size]
        test_dates = dates[sequence_length+train_size:sequence_length+len(X)]
        
        # 返回数据字典
        return {
            'train': {
                'X': X_train,
                'y': y_train,
                'dates': train_dates
            },
            'test': {
                'X': X_test,
                'y': y_test,
                'dates': test_dates
            },
            'feature_cols': feature_cols,
            'target_col': target_col
        }
    
    def save_processed_data(self, data: Dict, file_name: str) -> str:
        """
        保存处理后的数据
        
        Args:
            data: 要保存的数据
            file_name: 文件名
            
        Returns:
            保存的文件路径
        """
        os.makedirs(self.processed_dir, exist_ok=True)
        file_path = os.path.join(self.processed_dir, file_name)
        
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"数据已保存到 {file_path}")
        return file_path
    
    def load_processed_data(self, file_name: str) -> Dict:
        """
        加载处理后的数据
        
        Args:
            file_name: 文件名
            
        Returns:
            加载的数据
        """
        file_path = os.path.join(self.processed_dir, file_name)
        
        if not os.path.exists(file_path):
            logger.error(f"文件不存在: {file_path}")
            return {}
        
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            
            logger.info(f"从 {file_path} 加载数据成功")
            return data
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            return {}
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        处理缺失值
        
        Args:
            df: 包含缺失值的DataFrame
            
        Returns:
            处理后的DataFrame
        """
        if df.empty:
            return df
        
        # 复制数据以避免修改原始数据
        result_df = df.copy()
        
        # 获取配置
        method = self.config.get('missing_values', {}).get('method', 'ffill')
        limit = self.config.get('missing_values', {}).get('limit', 5)
        
        # 处理缺失值
        if method == 'ffill':
            # 前向填充
            result_df = result_df.fillna(method='ffill', limit=limit)
        elif method == 'bfill':
            # 后向填充
            result_df = result_df.fillna(method='bfill', limit=limit)
        elif method == 'interpolate':
            # 插值
            result_df = result_df.interpolate(method='linear', limit=limit, limit_direction='both')
        elif method == 'drop':
            # 删除包含缺失值的行
            result_df = result_df.dropna()
        elif method == 'zero':
            # 用0填充
            result_df = result_df.fillna(0)
        
        # 如果仍有缺失值，使用前向填充和后向填充的组合
        if result_df.isnull().any().any():
            result_df = result_df.fillna(method='ffill').fillna(method='bfill')
        
        return result_df
    
    def _calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算技术指标
        
        Args:
            df: 股票数据DataFrame
            
        Returns:
            添加了技术指标的DataFrame
        """
        if df.empty or 'close' not in df.columns:
            return df
        
        # 复制数据以避免修改原始数据
        result_df = df.copy()
        
        # 移动平均线
        result_df['ma5'] = result_df['close'].rolling(window=5).mean()
        result_df['ma10'] = result_df['close'].rolling(window=10).mean()
        result_df['ma20'] = result_df['close'].rolling(window=20).mean()
        result_df['ma60'] = result_df['close'].rolling(window=60).mean()
        
        # 相对强弱指标 (RSI)
        delta = result_df['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        
        rs = avg_gain / avg_loss
        result_df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = result_df['close'].ewm(span=12, adjust=False).mean()
        exp2 = result_df['close'].ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=9, adjust=False).mean()
        
        result_df['macd'] = macd
        result_df['macd_signal'] = signal
        result_df['macd_hist'] = macd - signal
        
        # 布林带
        result_df['bb_middle'] = result_df['close'].rolling(window=20).mean()
        result_df['bb_std'] = result_df['close'].rolling(window=20).std()
        result_df['bb_upper'] = result_df['bb_middle'] + (result_df['bb_std'] * 2)
        result_df['bb_lower'] = result_df['bb_middle'] - (result_df['bb_std'] * 2)
        
        return result_df
    
    def _calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算收益率
        
        Args:
            df: 股票数据DataFrame
            
        Returns:
            添加了收益率的DataFrame
        """
        if df.empty or 'close' not in df.columns:
            return df
        
        # 复制数据以避免修改原始数据
        result_df = df.copy()
        
        # 日收益率
        result_df['daily_return'] = result_df['close'].pct_change()
        
        # 累积收益率
        result_df['cumulative_return'] = (1 + result_df['daily_return']).cumprod() - 1
        
        # 未来n天收益率
        for days in [1, 3, 5, 10]:
            result_df[f'future_{days}d_return'] = result_df['close'].shift(-days) / result_df['close'] - 1
        
        return result_df