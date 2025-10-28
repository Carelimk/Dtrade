"""
iTransformer模型实现
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any, Union, Optional

from .base_model import BaseModel


class PositionalEncoding(nn.Module):
    """
    位置编码
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        # 创建位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        添加位置编码
        
        Args:
            x: 输入张量 [batch_size, seq_len, d_model]
            
        Returns:
            添加位置编码后的张量
        """
        return x + self.pe[:, :x.size(1)]


class iTransformerEncoder(nn.Module):
    """
    iTransformer编码器
    """
    def __init__(self, feature_dim: int, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, dropout: float = 0.1):
        super(iTransformerEncoder, self).__init__()
        
        # 特征投影
        self.feature_projection = nn.Linear(1, d_model)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 输出投影
        self.output_projection = nn.Linear(d_model, 1)
        
        # 特征维度
        self.feature_dim = feature_dim
        self.d_model = d_model
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, seq_len, feature_dim]
            
        Returns:
            输出张量 [batch_size, feature_dim, seq_len]
        """
        batch_size, seq_len, feature_dim = x.shape
        
        # 转置特征和序列维度
        x = x.permute(0, 2, 1).contiguous()  # [batch_size, feature_dim, seq_len]
        
        # 重塑为 [batch_size * feature_dim, seq_len, 1]
        x = x.view(batch_size * feature_dim, seq_len, 1)
        
        # 特征投影
        x = self.feature_projection(x)  # [batch_size * feature_dim, seq_len, d_model]
        
        # 位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码器
        x = self.transformer_encoder(x)
        
        # 输出投影
        x = self.output_projection(x)  # [batch_size * feature_dim, seq_len, 1]
        
        # 重塑回 [batch_size, feature_dim, seq_len]
        x = x.view(batch_size, feature_dim, seq_len)
        
        return x


class iTransformerTradingModel(BaseModel):
    """
    基于iTransformer的交易模型
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化模型
        
        Args:
            config: 模型配置
        """
        super().__init__(config)
        
        # 模型参数
        self.lookback_window = config.get('lookback_window', 60)
        self.prediction_horizon = config.get('prediction_horizon', 5)
        self.d_model = config.get('d_model', 64)
        self.nhead = config.get('nhead', 4)
        self.num_layers = config.get('num_layers', 2)
        self.dim_feedforward = config.get('dim_feedforward', 256)
        self.dropout = config.get('dropout', 0.1)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.batch_size = config.get('batch_size', 32)
        
        # 特征维度
        self.feature_dim = config.get('feature_dim', 10)
        
        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_gpu', True) else 'cpu')
        
        # 初始化模型
        self._init_model()
        
        # 优化器
        self.optimizer = None
        self.criterion = None
        
        # 训练数据
        self.train_data = []
        
    def _init_model(self) -> None:
        """
        初始化模型
        """
        # iTransformer编码器
        self.encoder = iTransformerEncoder(
            feature_dim=self.feature_dim,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout
        )
        
        # 预测头
        self.prediction_head = nn.Sequential(
            nn.Linear(self.feature_dim * self.lookback_window, 128),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(64, self.prediction_horizon)
        )
        
        # 交易决策头
        self.trading_head = nn.Sequential(
            nn.Linear(self.prediction_horizon + 10, 64),  # 预测 + 投资组合状态
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh()  # 输出范围 [-1, 1]，表示卖出/买入比例
        )
        
        # 移动到设备
        self.encoder = self.encoder.to(self.device)
        self.prediction_head = self.prediction_head.to(self.device)
        self.trading_head = self.trading_head.to(self.device)
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + 
            list(self.prediction_head.parameters()) + 
            list(self.trading_head.parameters()),
            lr=self.learning_rate
        )
        
        # 损失函数
        self.criterion = nn.MSELoss()
    
    def _preprocess_data(self, state: Dict[str, Any]) -> torch.Tensor:
        """
        预处理数据
        
        Args:
            state: 环境状态
            
        Returns:
            处理后的特征张量
        """
        # 获取市场数据
        market_data = state['market_data']
        
        # 提取特征
        features = []
        
        # 对每个资产提取特征
        for code, data in market_data.items():
            # 跳过宏观数据
            if code.startswith('macro_'):
                continue
                
            # 提取基本特征
            if 'close' in data and 'open' in data and 'high' in data and 'low' in data and 'volume' in data:
                # 价格和交易量
                price = data['close']
                open_price = data['open']
                high_price = data['high']
                low_price = data['low']
                volume = data['volume']
                
                # 计算收益率
                returns = data.get('returns', 0)
                
                # 计算波动率
                volatility = data.get('volatility', 0)
                
                # 技术指标
                ma5 = data.get('ma5', price)
                ma10 = data.get('ma10', price)
                ma20 = data.get('ma20', price)
                ma60 = data.get('ma60', price)
                
                rsi = data.get('rsi', 50)
                
                # 添加到特征列表
                features.append([
                    price, open_price, high_price, low_price, volume,
                    returns, volatility, ma5, ma10, ma20, ma60, rsi
                ])
        
        # 如果没有足够的特征，填充零
        while len(features) < self.feature_dim:
            features.append([0] * 12)
        
        # 如果特征太多，截断
        if len(features) > self.feature_dim:
            features = features[:self.feature_dim]
        
        # 转换为张量
        features_tensor = torch.tensor(features, dtype=torch.float32).to(self.device)
        
        # 添加投资组合状态
        portfolio_state = [
            state['cash_ratio']
        ]
        
        # 添加持仓比例
        position_ratios = []
        for code in market_data:
            if code in state['position_ratios']:
                position_ratios.append(state['position_ratios'][code])
            else:
                position_ratios.append(0.0)
        
        # 如果持仓数量不足，填充零
        while len(position_ratios) < self.feature_dim - 1:
            position_ratios.append(0.0)
        
        # 如果持仓太多，截断
        if len(position_ratios) > self.feature_dim - 1:
            position_ratios = position_ratios[:self.feature_dim - 1]
        
        portfolio_state.extend(position_ratios)
        portfolio_tensor = torch.tensor(portfolio_state, dtype=torch.float32).to(self.device)
        
        return features_tensor, portfolio_tensor
    
    def predict(self, state: Dict[str, Any]) -> Dict[str, float]:
        """
        预测交易动作
        
        Args:
            state: 环境状态
            
        Returns:
            交易动作
        """
        # 预处理数据
        features_tensor, portfolio_tensor = self._preprocess_data(state)
        
        # 确保模型处于评估模式
        self.encoder.eval()
        self.prediction_head.eval()
        self.trading_head.eval()
        
        with torch.no_grad():
            # 添加批次维度
            features_tensor = features_tensor.unsqueeze(0)  # [1, feature_dim, feature_size]
            
            # 假设我们有历史数据
            # 在实际应用中，需要从环境中获取历史数据
            # 这里简单地复制当前特征作为历史数据
            historical_features = features_tensor.repeat(1, 1, self.lookback_window)  # [1, feature_dim, lookback_window]
            
            # 编码特征
            encoded_features = self.encoder(historical_features)  # [1, feature_dim, lookback_window]
            
            # 展平编码特征
            flattened_features = encoded_features.view(1, -1)  # [1, feature_dim * lookback_window]
            
            # 预测未来价格变动
            price_predictions = self.prediction_head(flattened_features)  # [1, prediction_horizon]
            
            # 结合预测和投资组合状态
            combined_features = torch.cat([price_predictions, portfolio_tensor.unsqueeze(0)], dim=1)
            
            # 生成交易决策
            trading_decision = self.trading_head(combined_features).item()  # 单个值
        
        # 将决策转换为交易动作
        actions = {}
        
        # 获取市场数据
        market_data = state['market_data']
        
        # 对每个资产生成动作
        for i, code in enumerate(market_data):
            # 跳过宏观数据
            if code.startswith('macro_'):
                continue
                
            # 如果交易决策为正，买入；为负，卖出
            if i < self.feature_dim:
                # 简单地将全局决策应用于每个资产
                # 在实际应用中，可能需要更复杂的逻辑
                actions[code] = trading_decision
        
        return actions
    
    def train(self, state: Dict[str, Any], action: Dict[str, float], reward: float, next_state: Dict[str, Any], done: bool) -> None:
        """
        训练模型
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        # 收集训练数据
        self.train_data.append((state, action, reward, next_state, done))
        
        # 如果收集了足够的数据，进行批量训练
        if len(self.train_data) >= self.batch_size:
            self._batch_train()
    
    def _batch_train(self) -> None:
        """
        批量训练
        """
        # 确保模型处于训练模式
        self.encoder.train()
        self.prediction_head.train()
        self.trading_head.train()
        
        # 随机抽样
        indices = np.random.choice(len(self.train_data), self.batch_size, replace=False)
        batch_data = [self.train_data[i] for i in indices]
        
        # 提取数据
        states, actions, rewards, next_states, dones = zip(*batch_data)
        
        # 处理特征
        feature_tensors = []
        portfolio_tensors = []
        for state in states:
            features, portfolio = self._preprocess_data(state)
            feature_tensors.append(features)
            portfolio_tensors.append(portfolio)
        
        # 转换为批次张量
        feature_batch = torch.stack(feature_tensors)  # [batch_size, feature_dim, feature_size]
        portfolio_batch = torch.stack(portfolio_tensors)  # [batch_size, portfolio_size]
        
        # 假设我们有历史数据
        # 在实际应用中，需要从环境中获取历史数据
        # 这里简单地复制当前特征作为历史数据
        historical_features = feature_batch.repeat(1, 1, self.lookback_window)  # [batch_size, feature_dim, lookback_window]
        
        # 编码特征
        encoded_features = self.encoder(historical_features)  # [batch_size, feature_dim, lookback_window]
        
        # 展平编码特征
        flattened_features = encoded_features.view(self.batch_size, -1)  # [batch_size, feature_dim * lookback_window]
        
        # 预测未来价格变动
        price_predictions = self.prediction_head(flattened_features)  # [batch_size, prediction_horizon]
        
        # 结合预测和投资组合状态
        combined_features = torch.cat([price_predictions, portfolio_batch], dim=1)
        
        # 生成交易决策
        trading_decisions = self.trading_head(combined_features)  # [batch_size, 1]
        
        # 计算目标值（使用奖励作为目标）
        target_values = torch.tensor(rewards, dtype=torch.float32).view(-1, 1).to(self.device)
        
        # 计算损失
        loss = self.criterion(trading_decisions, target_values)
        
        # 反向传播和优化
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 清空训练数据
        self.train_data = []
    
    def _save_model(self, path: str) -> None:
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        torch.save({
            'encoder_state_dict': self.encoder.state_dict(),
            'prediction_head_state_dict': self.prediction_head.state_dict(),
            'trading_head_state_dict': self.trading_head.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, path)
    
    def _load_model(self, path: str) -> None:
        """
        加载模型
        
        Args:
            path: 加载路径
        """
        checkpoint = torch.load(path)
        
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.prediction_head.load_state_dict(checkpoint['prediction_head_state_dict'])
        self.trading_head.load_state_dict(checkpoint['trading_head_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 更新配置
        self.config.update(checkpoint['config'])
    
    def _evaluate_model(self, test_data: Any) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估结果
        """
        # 在实际应用中，需要实现具体的评估逻辑
        return {
            'mse': 0.0,
            'mae': 0.0,
            'accuracy': 0.0
        }