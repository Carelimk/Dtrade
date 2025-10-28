"""
交易决策模型，输入市场数据和持仓状态，输出交易指令
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Any, Union, Optional

from .base_model import BaseModel
from .portfolio_state import PortfolioState

class TradingModel(BaseModel):
    """
    交易决策模型，继承自BaseModel
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化交易决策模型
        
        Args:
            config: 模型配置参数
        """
        super().__init__(config)
    
    def _init_model(self) -> None:
        """
        初始化模型结构
        """
        # 获取配置参数
        self.input_dim = self.config.get('input_dim', 10)  # 输入特征维度
        self.hidden_dim = self.config.get('hidden_dim', 64)  # 隐藏层维度
        self.output_dim = self.config.get('output_dim', 1)  # 输出维度
        self.num_layers = self.config.get('num_layers', 2)  # 层数
        
        # 定义模型结构
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            *[nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ) for _ in range(self.num_layers - 1)],
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.Tanh()  # 输出范围为[-1, 1]，表示卖出/买入的比例
        ).to(self.device)
        
        # 定义优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.get('learning_rate', 0.001)
        )
        
        # 定义损失函数
        self.criterion = nn.MSELoss()
    
    def predict(self, market_data: pd.DataFrame, portfolio_state: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        根据市场数据和当前投资组合状态预测下一步操作
        
        Args:
            market_data: 市场数据，包含价格、交易量等信息
            portfolio_state: 当前投资组合状态，包含持仓、现金等信息
            
        Returns:
            预测的操作，例如买入/卖出的比例或具体数量
        """
        # 数据预处理
        X = self._preprocess_data(market_data, portfolio_state)
        
        # 转换为张量
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()
        
        return predictions
    
    def _preprocess_data(self, market_data: pd.DataFrame, portfolio_state: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        预处理数据
        
        Args:
            market_data: 市场数据
            portfolio_state: 投资组合状态
            
        Returns:
            预处理后的特征矩阵
        """
        # 提取特征
        features = []
        
        # 市场数据特征
        if not market_data.empty:
            # 价格特征
            if 'close' in market_data.columns:
                # 计算价格变化率
                market_data['price_change'] = market_data['close'].pct_change()
                market_data['price_change_5d'] = market_data['close'].pct_change(5)
                market_data['price_change_10d'] = market_data['close'].pct_change(10)
                
                # 计算移动平均
                market_data['ma5'] = market_data['close'].rolling(window=5).mean()
                market_data['ma10'] = market_data['close'].rolling(window=10).mean()
                market_data['ma20'] = market_data['close'].rolling(window=20).mean()
                
                # 计算相对强弱指标 (RSI)
                delta = market_data['close'].diff()
                gain = delta.where(delta > 0, 0)
                loss = -delta.where(delta < 0, 0)
                avg_gain = gain.rolling(window=14).mean()
                avg_loss = loss.rolling(window=14).mean()
                rs = avg_gain / avg_loss
                market_data['rsi'] = 100 - (100 / (1 + rs))
            
            # 交易量特征
            if 'volume' in market_data.columns:
                market_data['volume_change'] = market_data['volume'].pct_change()
                market_data['volume_ma5'] = market_data['volume'].rolling(window=5).mean()
            
            # 填充缺失值
            market_data = market_data.fillna(0)
            
            # 选择最新的数据点
            latest_data = market_data.iloc[-1]
            
            # 添加市场特征
            for col in market_data.columns:
                if col != 'date' and col != 'code':
                    features.append(latest_data[col])
        
        # 投资组合状态特征
        if portfolio_state:
            # 添加现金比例
            features.append(portfolio_state.get('cash_ratio', 0))
            
            # 添加持仓比例
            for position_ratio in portfolio_state.get('position_ratios', []):
                features.append(position_ratio)
        
        # 转换为numpy数组
        return np.array(features).reshape(1, -1)
    
    def train(self, train_data: Dict[str, Any], valid_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        训练模型
        
        Args:
            train_data: 训练数据，包含特征和标签
            valid_data: 验证数据，包含特征和标签
            
        Returns:
            训练结果，包含损失、准确率等信息
        """
        # 获取训练参数
        epochs = self.config.get('epochs', 100)
        batch_size = self.config.get('batch_size', 32)
        
        # 获取训练数据
        X_train = train_data['X']
        y_train = train_data['y']
        
        # 转换为张量
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        
        # 创建数据加载器
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        
        # 验证数据
        if valid_data:
            X_valid = valid_data['X']
            y_valid = valid_data['y']
            X_valid_tensor = torch.FloatTensor(X_valid).to(self.device)
            y_valid_tensor = torch.FloatTensor(y_valid).to(self.device)
        
        # 训练模型
        self.model.train()
        train_losses = []
        valid_losses = []
        
        for epoch in range(epochs):
            # 训练一个epoch
            epoch_loss = 0
            for X_batch, y_batch in train_loader:
                # 前向传播
                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            # 计算平均损失
            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # 验证
            if valid_data:
                self.model.eval()
                with torch.no_grad():
                    valid_outputs = self.model(X_valid_tensor)
                    valid_loss = self.criterion(valid_outputs, y_valid_tensor).item()
                    valid_losses.append(valid_loss)
                self.model.train()
            
            # 打印进度
            if (epoch + 1) % 10 == 0:
                if valid_data:
                    print(f'Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Valid Loss: {valid_loss:.4f}')
                else:
                    print(f'Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}')
        
        # 返回训练结果
        results = {
            'train_losses': train_losses,
            'final_train_loss': train_losses[-1]
        }
        
        if valid_data:
            results['valid_losses'] = valid_losses
            results['final_valid_loss'] = valid_losses[-1]
        
        return results
    
    def _save_model(self, path: str) -> None:
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        # 保存模型参数
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, path)
    
    def _load_model(self, path: str) -> None:
        """
        加载模型
        
        Args:
            path: 加载路径
        """
        # 加载模型参数
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 更新配置
        self.config.update(checkpoint['config'])
    
    def _evaluate_model(self, test_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估模型
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估结果
        """
        # 获取测试数据
        X_test = test_data['X']
        y_test = test_data['y']
        
        # 转换为张量
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_test_tensor = torch.FloatTensor(y_test).to(self.device)
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(X_test_tensor).cpu().numpy()
        
        # 计算评估指标
        mse = np.mean((y_pred - y_test) ** 2)
        mae = np.mean(np.abs(y_pred - y_test))
        
        return {
            'mse': mse,
            'mae': mae,
            'predictions': y_pred
        }


class LSTMTradingModel(TradingModel):
    """
    基于LSTM的交易决策模型
    """
    
    def _init_model(self) -> None:
        """
        初始化LSTM模型结构
        """
        # 获取配置参数
        self.input_dim = self.config.get('input_dim', 10)  # 输入特征维度
        self.hidden_dim = self.config.get('hidden_dim', 64)  # 隐藏层维度
        self.output_dim = self.config.get('output_dim', 1)  # 输出维度
        self.num_layers = self.config.get('num_layers', 2)  # LSTM层数
        self.sequence_length = self.config.get('sequence_length', 10)  # 序列长度
        
        # 定义LSTM模型
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=0.2 if self.num_layers > 1 else 0
        ).to(self.device)
        
        # 定义输出层
        self.fc = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(self.hidden_dim // 2, self.output_dim),
            nn.Tanh()  # 输出范围为[-1, 1]，表示卖出/买入的比例
        ).to(self.device)
        
        # 定义优化器
        self.optimizer = optim.Adam(
            list(self.lstm.parameters()) + list(self.fc.parameters()),
            lr=self.config.get('learning_rate', 0.001)
        )
        
        # 定义损失函数
        self.criterion = nn.MSELoss()
    
    def predict(self, market_data: pd.DataFrame, portfolio_state: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        使用LSTM模型预测
        
        Args:
            market_data: 市场数据
            portfolio_state: 投资组合状态
            
        Returns:
            预测结果
        """
        # 数据预处理
        X = self._preprocess_data(market_data, portfolio_state)
        
        # 确保输入是序列形式
        if len(X.shape) == 2:
            X = X.reshape(1, self.sequence_length, -1)
        
        # 转换为张量
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # 预测
        self.lstm.eval()
        self.fc.eval()
        with torch.no_grad():
            lstm_out, _ = self.lstm(X_tensor)
            predictions = self.fc(lstm_out[:, -1, :]).cpu().numpy()
        
        return predictions
    
    def _preprocess_data(self, market_data: pd.DataFrame, portfolio_state: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        为LSTM模型预处理数据
        
        Args:
            market_data: 市场数据
            portfolio_state: 投资组合状态
            
        Returns:
            预处理后的特征序列
        """
        # 提取特征序列
        feature_sequences = []
        
        # 确保有足够的历史数据
        if len(market_data) < self.sequence_length:
            # 如果数据不足，用0填充
            padding_length = self.sequence_length - len(market_data)
            market_data = pd.concat([
                pd.DataFrame([market_data.iloc[0]] * padding_length),
                market_data
            ]).reset_index(drop=True)
        
        # 选择最近的sequence_length个数据点
        recent_data = market_data.iloc[-self.sequence_length:]
        
        # 提取特征
        for _, row in recent_data.iterrows():
            features = []
            
            # 市场数据特征
            for col in market_data.columns:
                if col != 'date' and col != 'code':
                    features.append(row[col])
            
            # 投资组合状态特征
            if portfolio_state:
                features.append(portfolio_state.get('cash_ratio', 0))
                for position_ratio in portfolio_state.get('position_ratios', []):
                    features.append(position_ratio)
            
            feature_sequences.append(features)
        
        # 转换为numpy数组
        return np.array(feature_sequences).reshape(1, self.sequence_length, -1)
    
    def _save_model(self, path: str) -> None:
        """
        保存LSTM模型
        
        Args:
            path: 保存路径
        """
        torch.save({
            'lstm_state_dict': self.lstm.state_dict(),
            'fc_state_dict': self.fc.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, path)
    
    def _load_model(self, path: str) -> None:
        """
        加载LSTM模型
        
        Args:
            path: 加载路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.lstm.load_state_dict(checkpoint['lstm_state_dict'])
        self.fc.load_state_dict(checkpoint['fc_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 更新配置
        self.config.update(checkpoint['config'])
    
    def train(self, train_data: Dict[str, Any], valid_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        训练LSTM模型
        
        Args:
            train_data: 训练数据
            valid_data: 验证数据
            
        Returns:
            训练结果
        """
        # 获取训练参数
        epochs = self.config.get('epochs', 100)
        batch_size = self.config.get('batch_size', 32)
        
        # 获取训练数据
        X_train = train_data['X']
        y_train = train_data['y']
        
        # 转换为张量
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        
        # 创建数据加载器
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        
        # 验证数据
        if valid_data:
            X_valid = valid_data['X']
            y_valid = valid_data['y']
            X_valid_tensor = torch.FloatTensor(X_valid).to(self.device)
            y_valid_tensor = torch.FloatTensor(y_valid).to(self.device)
        
        # 训练模型
        self.lstm.train()
        self.fc.train()
        train_losses = []
        valid_losses = []
        
        for epoch in range(epochs):
            # 训练一个epoch
            epoch_loss = 0
            for X_batch, y_batch in train_loader:
                # 前向传播
                self.optimizer.zero_grad()
                lstm_out, _ = self.lstm(X_batch)
                outputs = self.fc(lstm_out[:, -1, :])
                loss = self.criterion(outputs, y_batch)
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            # 计算平均损失
            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # 验证
            if valid_data:
                self.lstm.eval()
                self.fc.eval()
                with torch.no_grad():
                    lstm_out, _ = self.lstm(X_valid_tensor)
                    valid_outputs = self.fc(lstm_out[:, -1, :])
                    valid_loss = self.criterion(valid_outputs, y_valid_tensor).item()
                    valid_losses.append(valid_loss)
                self.lstm.train()
                self.fc.train()
            
            # 打印进度
            if (epoch + 1) % 10 == 0:
                if valid_data:
                    print(f'Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Valid Loss: {valid_loss:.4f}')
                else:
                    print(f'Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}')
        
        # 返回训练结果
        results = {
            'train_losses': train_losses,
            'final_train_loss': train_losses[-1]
        }
        
        if valid_data:
            results['valid_losses'] = valid_losses
            results['final_valid_loss'] = valid_losses[-1]
        
        return results