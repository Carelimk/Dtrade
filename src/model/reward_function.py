"""
奖励函数定义，用于强化学习模型的训练
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Union, Optional


class RewardFunction:
    """
    奖励函数基类，定义奖励函数的接口
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化奖励函数
        
        Args:
            config: 奖励函数配置
        """
        self.config = config
    
    def calculate(self, 
                  current_state: Dict[str, Any], 
                  action: Any, 
                  next_state: Dict[str, Any]) -> float:
        """
        计算奖励值
        
        Args:
            current_state: 当前状态
            action: 执行的动作
            next_state: 执行动作后的状态
            
        Returns:
            奖励值
        """
        raise NotImplementedError("Subclasses must implement calculate method")


class ReturnReward(RewardFunction):
    """
    基于收益率的奖励函数
    """
    
    def calculate(self, 
                  current_state: Dict[str, Any], 
                  action: Any, 
                  next_state: Dict[str, Any]) -> float:
        """
        计算基于收益率的奖励
        
        Args:
            current_state: 当前状态，包含当前投资组合价值
            action: 执行的动作
            next_state: 执行动作后的状态，包含新的投资组合价值
            
        Returns:
            基于收益率的奖励值
        """
        # 获取当前和下一个状态的投资组合价值
        current_value = current_state.get('portfolio_value', 0)
        next_value = next_state.get('portfolio_value', 0)
        
        # 计算收益率
        if current_value > 0:
            return_rate = (next_value - current_value) / current_value
        else:
            return_rate = 0
        
        # 根据配置进行缩放
        scale = self.config.get('scale', 100)
        
        return return_rate * scale


class SharpeReward(RewardFunction):
    """
    基于夏普比率的奖励函数
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化夏普比率奖励函数
        
        Args:
            config: 奖励函数配置
        """
        super().__init__(config)
        self.returns_history = []
        self.window_size = config.get('window_size', 20)
        self.risk_free_rate = config.get('risk_free_rate', 0.0)
        self.scale = config.get('scale', 1.0)
    
    def calculate(self, 
                  current_state: Dict[str, Any], 
                  action: Any, 
                  next_state: Dict[str, Any]) -> float:
        """
        计算基于夏普比率的奖励
        
        Args:
            current_state: 当前状态
            action: 执行的动作
            next_state: 执行动作后的状态
            
        Returns:
            基于夏普比率的奖励值
        """
        # 获取当前和下一个状态的投资组合价值
        current_value = current_state.get('portfolio_value', 0)
        next_value = next_state.get('portfolio_value', 0)
        
        # 计算收益率
        if current_value > 0:
            return_rate = (next_value - current_value) / current_value
        else:
            return_rate = 0
        
        # 添加到历史记录
        self.returns_history.append(return_rate)
        
        # 保持历史记录在窗口大小内
        if len(self.returns_history) > self.window_size:
            self.returns_history.pop(0)
        
        # 如果历史记录不足，返回当前收益率
        if len(self.returns_history) < 2:
            return return_rate * self.scale
        
        # 计算夏普比率
        returns_array = np.array(self.returns_history)
        mean_return = np.mean(returns_array)
        std_return = np.std(returns_array)
        
        # 避免除以零
        if std_return == 0:
            sharpe_ratio = 0
        else:
            sharpe_ratio = (mean_return - self.risk_free_rate) / std_return
        
        # 缩放奖励
        return sharpe_ratio * self.scale


class AnnualizedReturnReward(RewardFunction):
    """
    基于年化收益率的奖励函数
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化年化收益率奖励函数
        
        Args:
            config: 奖励函数配置
        """
        super().__init__(config)
        self.trading_days_per_year = config.get('trading_days_per_year', 252)
        self.scale = config.get('scale', 1.0)
        self.initial_value = None
        self.day_count = 0
    
    def calculate(self, 
                  current_state: Dict[str, Any], 
                  action: Any, 
                  next_state: Dict[str, Any]) -> float:
        """
        计算基于年化收益率的奖励
        
        Args:
            current_state: 当前状态
            action: 执行的动作
            next_state: 执行动作后的状态
            
        Returns:
            基于年化收益率的奖励值
        """
        # 获取当前和下一个状态的投资组合价值
        current_value = current_state.get('portfolio_value', 0)
        next_value = next_state.get('portfolio_value', 0)
        
        # 如果是第一次计算，记录初始值
        if self.initial_value is None:
            self.initial_value = current_value
        
        # 增加天数计数
        self.day_count += 1
        
        # 计算当前收益率
        if current_value > 0:
            return_rate = (next_value - current_value) / current_value
        else:
            return_rate = 0
        
        # 如果天数不足，返回当前收益率
        if self.day_count < 2:
            return return_rate * self.scale
        
        # 计算总收益率
        if self.initial_value > 0:
            total_return = (next_value - self.initial_value) / self.initial_value
        else:
            total_return = 0
        
        # 计算年化收益率
        if self.day_count > 0:
            annualized_return = (1 + total_return) ** (self.trading_days_per_year / self.day_count) - 1
        else:
            annualized_return = 0
        
        # 缩放奖励
        return annualized_return * self.scale


class RiskAdjustedReturnReward(RewardFunction):
    """
    基于风险调整后收益的奖励函数
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化风险调整后收益奖励函数
        
        Args:
            config: 奖励函数配置
        """
        super().__init__(config)
        self.returns_history = []
        self.window_size = config.get('window_size', 20)
        self.risk_weight = config.get('risk_weight', 0.5)
        self.return_weight = config.get('return_weight', 0.5)
        self.scale = config.get('scale', 1.0)
    
    def calculate(self, 
                  current_state: Dict[str, Any], 
                  action: Any, 
                  next_state: Dict[str, Any]) -> float:
        """
        计算基于风险调整后收益的奖励
        
        Args:
            current_state: 当前状态
            action: 执行的动作
            next_state: 执行动作后的状态
            
        Returns:
            基于风险调整后收益的奖励值
        """
        # 获取当前和下一个状态的投资组合价值
        current_value = current_state.get('portfolio_value', 0)
        next_value = next_state.get('portfolio_value', 0)
        
        # 计算收益率
        if current_value > 0:
            return_rate = (next_value - current_value) / current_value
        else:
            return_rate = 0
        
        # 添加到历史记录
        self.returns_history.append(return_rate)
        
        # 保持历史记录在窗口大小内
        if len(self.returns_history) > self.window_size:
            self.returns_history.pop(0)
        
        # 如果历史记录不足，返回当前收益率
        if len(self.returns_history) < 2:
            return return_rate * self.scale
        
        # 计算风险（波动率）
        returns_array = np.array(self.returns_history)
        volatility = np.std(returns_array)
        
        # 计算平均收益率
        mean_return = np.mean(returns_array)
        
        # 计算风险调整后的收益
        # 收益部分为正向奖励，风险部分为负向惩罚
        risk_adjusted_return = (self.return_weight * mean_return) - (self.risk_weight * volatility)
        
        # 缩放奖励
        return risk_adjusted_return * self.scale


class CompositeReward(RewardFunction):
    """
    组合奖励函数，可以组合多个奖励函数
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化组合奖励函数
        
        Args:
            config: 奖励函数配置，包含子奖励函数列表和权重
        """
        super().__init__(config)
        self.reward_functions = []
        self.weights = []
        
        # 创建子奖励函数
        reward_configs = config.get('reward_configs', [])
        for reward_config in reward_configs:
            reward_type = reward_config.get('type')
            weight = reward_config.get('weight', 1.0)
            
            if reward_type == 'return':
                reward_function = ReturnReward(reward_config)
            elif reward_type == 'sharpe':
                reward_function = SharpeReward(reward_config)
            elif reward_type == 'annualized_return':
                reward_function = AnnualizedReturnReward(reward_config)
            elif reward_type == 'risk_adjusted_return':
                reward_function = RiskAdjustedReturnReward(reward_config)
            else:
                continue
            
            self.reward_functions.append(reward_function)
            self.weights.append(weight)
        
        # 归一化权重
        if self.weights:
            total_weight = sum(self.weights)
            if total_weight > 0:
                self.weights = [w / total_weight for w in self.weights]
    
    def calculate(self, 
                  current_state: Dict[str, Any], 
                  action: Any, 
                  next_state: Dict[str, Any]) -> float:
        """
        计算组合奖励
        
        Args:
            current_state: 当前状态
            action: 执行的动作
            next_state: 执行动作后的状态
            
        Returns:
            组合奖励值
        """
        # 如果没有子奖励函数，返回0
        if not self.reward_functions:
            return 0
        
        # 计算加权奖励
        total_reward = 0
        for i, reward_function in enumerate(self.reward_functions):
            reward = reward_function.calculate(current_state, action, next_state)
            weight = self.weights[i]
            total_reward += reward * weight
        
        return total_reward


class TransactionCostPenalty(RewardFunction):
    """
    交易成本惩罚，可以与其他奖励函数组合使用
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化交易成本惩罚
        
        Args:
            config: 配置参数
        """
        super().__init__(config)
        self.commission_rate = config.get('commission_rate', 0.001)
        self.slippage_rate = config.get('slippage_rate', 0.001)
        self.scale = config.get('scale', 1.0)
    
    def calculate(self, 
                  current_state: Dict[str, Any], 
                  action: Any, 
                  next_state: Dict[str, Any]) -> float:
        """
        计算交易成本惩罚
        
        Args:
            current_state: 当前状态
            action: 执行的动作
            next_state: 执行动作后的状态
            
        Returns:
            交易成本惩罚值（负值）
        """
        # 获取交易金额
        transaction_amount = next_state.get('transaction_amount', 0)
        
        # 计算交易成本
        commission_cost = transaction_amount * self.commission_rate
        slippage_cost = transaction_amount * self.slippage_rate
        total_cost = commission_cost + slippage_cost
        
        # 返回负值作为惩罚
        return -total_cost * self.scale


def create_reward_function(config: Dict[str, Any]) -> RewardFunction:
    """
    创建奖励函数
    
    Args:
        config: 奖励函数配置
        
    Returns:
        奖励函数实例
    """
    reward_type = config.get('type', 'return')
    
    if reward_type == 'return':
        return ReturnReward(config)
    elif reward_type == 'sharpe':
        return SharpeReward(config)
    elif reward_type == 'annualized_return':
        return AnnualizedReturnReward(config)
    elif reward_type == 'risk_adjusted_return':
        return RiskAdjustedReturnReward(config)
    elif reward_type == 'composite':
        return CompositeReward(config)
    elif reward_type == 'transaction_cost':
        return TransactionCostPenalty(config)
    else:
        # 默认使用收益率奖励
        return ReturnReward(config)