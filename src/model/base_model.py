"""
模型基类，定义所有交易模型的通用接口
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Union, Optional

class BaseModel(ABC):
    """
    交易模型基类，定义了所有交易模型需要实现的接口
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化模型
        
        Args:
            config: 模型配置参数
        """
        self.config = config
        self.model_name = config.get('model_name', self.__class__.__name__)
        self.model_dir = config.get('model_dir', os.path.join('models', self.model_name))
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建模型目录
        os.makedirs(self.model_dir, exist_ok=True)
        
        # 初始化模型
        self._init_model()
    
    @abstractmethod
    def _init_model(self) -> None:
        """
        初始化具体模型结构，子类必须实现
        """
        pass
    
    @abstractmethod
    def predict(self, market_data: pd.DataFrame, portfolio_state: Optional[Dict[str, Any]] = None) -> np.ndarray:
        """
        根据市场数据和当前投资组合状态预测下一步操作
        
        Args:
            market_data: 市场数据，包含价格、交易量等信息
            portfolio_state: 当前投资组合状态，包含持仓、现金等信息
            
        Returns:
            预测的操作，例如买入/卖出的比例或具体数量
        """
        pass
    
    @abstractmethod
    def train(self, train_data: Dict[str, Any], valid_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        训练模型
        
        Args:
            train_data: 训练数据
            valid_data: 验证数据
            
        Returns:
            训练结果，包含损失、准确率等信息
        """
        pass
    
    def save(self, path: Optional[str] = None) -> str:
        """
        保存模型
        
        Args:
            path: 保存路径，如果为None则使用默认路径
            
        Returns:
            实际保存的路径
        """
        if path is None:
            path = os.path.join(self.model_dir, f"{self.model_name}.pth")
        
        # 确保目录存在
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # 保存模型
        self._save_model(path)
        return path
    
    @abstractmethod
    def _save_model(self, path: str) -> None:
        """
        保存模型的具体实现，子类必须实现
        
        Args:
            path: 保存路径
        """
        pass
    
    def load(self, path: Optional[str] = None) -> None:
        """
        加载模型
        
        Args:
            path: 加载路径，如果为None则使用默认路径
        """
        if path is None:
            path = os.path.join(self.model_dir, f"{self.model_name}.pth")
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"模型文件不存在: {path}")
        
        # 加载模型
        self._load_model(path)
    
    @abstractmethod
    def _load_model(self, path: str) -> None:
        """
        加载模型的具体实现，子类必须实现
        
        Args:
            path: 加载路径
        """
        pass
    
    def evaluate(self, test_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估模型性能
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估结果，包含各种性能指标
        """
        # 默认实现，子类可以重写以提供更具体的评估逻辑
        return self._evaluate_model(test_data)
    
    @abstractmethod
    def _evaluate_model(self, test_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        评估模型的具体实现，子类必须实现
        
        Args:
            test_data: 测试数据
            
        Returns:
            评估结果
        """
        pass