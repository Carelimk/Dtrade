"""
交易环境模拟，处理模型输出对持仓的影响
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Union, Optional
from datetime import datetime, timedelta

from .portfolio_state import PortfolioState
from .reward_function import RewardFunction, create_reward_function


class TradingEnvironment:
    """
    交易环境，模拟交易过程
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化交易环境
        
        Args:
            config: 环境配置
        """
        self.config = config
        
        # 初始资金
        self.initial_cash = config.get('initial_cash', 1000000.0)
        
        # 交易成本
        self.commission_rate = config.get('commission_rate', 0.001)
        self.slippage_rate = config.get('slippage_rate', 0.001)
        
        # 创建投资组合状态
        self.portfolio = PortfolioState(self.initial_cash)
        
        # 创建奖励函数
        reward_config = config.get('reward_config', {'type': 'return'})
        self.reward_function = create_reward_function(reward_config)
        
        # 市场数据
        self.market_data = {}
        self.current_date = None
        self.dates = []
        self.current_step = 0
        
        # 历史记录
        self.history = {
            'portfolio_value': [],
            'cash': [],
            'positions': [],
            'actions': [],
            'rewards': [],
            'dates': []
        }
        
        # 是否结束
        self.done = False
    
    def reset(self) -> Dict[str, Any]:
        """
        重置环境
        
        Returns:
            初始状态
        """
        # 重置投资组合
        self.portfolio = PortfolioState(self.initial_cash)
        
        # 重置步数和日期
        self.current_step = 0
        if self.dates:
            self.current_date = self.dates[0]
        
        # 重置历史记录
        self.history = {
            'portfolio_value': [self.initial_cash],
            'cash': [self.initial_cash],
            'positions': [{}],
            'actions': [],
            'rewards': [],
            'dates': [self.current_date] if self.current_date else []
        }
        
        # 重置结束标志
        self.done = False
        
        # 返回初始状态
        return self._get_state()
    
    def step(self, action: Dict[str, float]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        执行一步交易
        
        Args:
            action: 交易动作，例如 {'000001.SZ': 0.5, '000002.SZ': -0.3}
                   正值表示买入比例，负值表示卖出比例
        
        Returns:
            (下一个状态, 奖励, 是否结束, 额外信息)
        """
        if self.done:
            return self._get_state(), 0, True, {}
        
        # 保存当前状态
        current_state = self._get_state()
        
        # 更新当前日期
        self.current_step += 1
        if self.current_step < len(self.dates):
            self.current_date = self.dates[self.current_step]
        else:
            self.done = True
            return current_state, 0, True, {}
        
        # 获取当前市场数据
        current_market_data = self._get_current_market_data()
        
        # 执行交易
        transaction_amount = 0
        for code, ratio in action.items():
            if code in current_market_data:
                price = current_market_data[code].get('close', 0)
                if price <= 0:
                    continue
                
                # 计算交易数量
                if ratio > 0:  # 买入
                    cash_to_use = self.portfolio.cash * ratio
                    shares_to_buy = cash_to_use / price
                    cost = cash_to_use * (1 + self.commission_rate + self.slippage_rate)
                    if cost <= self.portfolio.cash:
                        self.portfolio.buy(code, shares_to_buy, price)
                        transaction_amount += cash_to_use
                
                elif ratio < 0:  # 卖出
                    if code in self.portfolio.positions:
                        shares_to_sell = self.portfolio.positions[code] * abs(ratio)
                        self.portfolio.sell(code, shares_to_sell, price)
                        transaction_amount += shares_to_sell * price
        
        # 更新投资组合价值
        self.portfolio.update_value(current_market_data)
        
        # 获取新状态
        next_state = self._get_state()
        next_state['transaction_amount'] = transaction_amount
        
        # 计算奖励
        reward = self.reward_function.calculate(current_state, action, next_state)
        
        # 更新历史记录
        self.history['portfolio_value'].append(self.portfolio.total_value)
        self.history['cash'].append(self.portfolio.cash)
        self.history['positions'].append(self.portfolio.positions.copy())
        self.history['actions'].append(action)
        self.history['rewards'].append(reward)
        self.history['dates'].append(self.current_date)
        
        return next_state, reward, self.done, {}
    
    def _get_state(self) -> Dict[str, Any]:
        """
        获取当前状态
        
        Returns:
            当前状态
        """
        state = {
            'portfolio_value': self.portfolio.total_value,
            'cash': self.portfolio.cash,
            'positions': self.portfolio.positions.copy(),
            'date': self.current_date,
            'market_data': self._get_current_market_data()
        }
        
        # 计算持仓比例
        state['cash_ratio'] = self.portfolio.cash / self.portfolio.total_value if self.portfolio.total_value > 0 else 0
        state['position_ratios'] = {}
        for code, shares in self.portfolio.positions.items():
            if code in state['market_data']:
                price = state['market_data'][code].get('close', 0)
                position_value = shares * price
                state['position_ratios'][code] = position_value / self.portfolio.total_value if self.portfolio.total_value > 0 else 0
        
        return state
    
    def _get_current_market_data(self) -> Dict[str, Dict[str, float]]:
        """
        获取当前日期的市场数据
        
        Returns:
            当前市场数据
        """
        if not self.current_date:
            return {}
        
        current_data = {}
        for code, data in self.market_data.items():
            if self.current_date in data.index:
                row = data.loc[self.current_date]
                current_data[code] = row.to_dict()
        
        return current_data
    
    def set_market_data(self, market_data: Dict[str, pd.DataFrame]) -> None:
        """
        设置市场数据
        
        Args:
            market_data: 市场数据，格式为 {code: dataframe}
        """
        self.market_data = market_data
        
        # 提取所有日期并排序
        all_dates = set()
        for code, data in market_data.items():
            if isinstance(data.index, pd.DatetimeIndex):
                all_dates.update(data.index.tolist())
            else:
                # 尝试将日期列转换为日期类型
                if 'date' in data.columns:
                    data['date'] = pd.to_datetime(data['date'])
                    data.set_index('date', inplace=True)
                    all_dates.update(data.index.tolist())
        
        self.dates = sorted(list(all_dates))
        if self.dates:
            self.current_date = self.dates[0]
    
    def get_performance(self) -> Dict[str, Any]:
        """
        获取投资组合表现
        
        Returns:
            投资组合表现指标
        """
        if not self.history['portfolio_value']:
            return {
                'total_return': 0,
                'annual_return': 0,
                'sharpe_ratio': 0,
                'max_drawdown': 0
            }
        
        # 计算收益率序列
        values = np.array(self.history['portfolio_value'])
        returns = np.diff(values) / values[:-1]
        
        # 计算总收益率
        total_return = (values[-1] - values[0]) / values[0] if values[0] > 0 else 0
        
        # 计算年化收益率
        if len(self.history['dates']) > 1:
            start_date = self.history['dates'][0]
            end_date = self.history['dates'][-1]
            if isinstance(start_date, str):
                start_date = datetime.strptime(start_date, '%Y-%m-%d')
            if isinstance(end_date, str):
                end_date = datetime.strptime(end_date, '%Y-%m-%d')
            
            days = (end_date - start_date).days
            if days > 0:
                annual_return = (1 + total_return) ** (365 / days) - 1
            else:
                annual_return = 0
        else:
            annual_return = 0
        
        # 计算夏普比率
        if len(returns) > 0:
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            risk_free_rate = self.config.get('risk_free_rate', 0.0) / 252  # 日化无风险利率
            sharpe_ratio = (mean_return - risk_free_rate) / std_return if std_return > 0 else 0
        else:
            sharpe_ratio = 0
        
        # 计算最大回撤
        max_drawdown = 0
        peak = values[0]
        for value in values:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak if peak > 0 else 0
            max_drawdown = max(max_drawdown, drawdown)
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_value': values[-1] if len(values) > 0 else 0
        }
    
    def render(self, mode: str = 'human') -> None:
        """
        渲染环境
        
        Args:
            mode: 渲染模式
        """
        if mode == 'human':
            print(f"Date: {self.current_date}")
            print(f"Portfolio Value: {self.portfolio.total_value:.2f}")
            print(f"Cash: {self.portfolio.cash:.2f}")
            print("Positions:")
            for code, shares in self.portfolio.positions.items():
                market_data = self._get_current_market_data()
                if code in market_data:
                    price = market_data[code].get('close', 0)
                    value = shares * price
                    print(f"  {code}: {shares:.2f} shares, {value:.2f} value")
            print("---")


class MultiAssetTradingEnvironment(TradingEnvironment):
    """
    多资产交易环境，支持多种资产类型
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化多资产交易环境
        
        Args:
            config: 环境配置
        """
        super().__init__(config)
        
        # 资产类型
        self.asset_types = config.get('asset_types', {})  # {code: type}
        
        # 资产权重限制
        self.weight_limits = config.get('weight_limits', {})  # {type: (min, max)}
        
        # 默认权重限制
        self.default_weight_limit = config.get('default_weight_limit', (0.0, 1.0))
    
    def step(self, action: Dict[str, float]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        执行一步交易，并考虑资产权重限制
        
        Args:
            action: 交易动作
            
        Returns:
            (下一个状态, 奖励, 是否结束, 额外信息)
        """
        if self.done:
            return self._get_state(), 0, True, {}
        
        # 保存当前状态
        current_state = self._get_state()
        
        # 更新当前日期
        self.current_step += 1
        if self.current_step < len(self.dates):
            self.current_date = self.dates[self.current_step]
        else:
            self.done = True
            return current_state, 0, True, {}
        
        # 获取当前市场数据
        current_market_data = self._get_current_market_data()
        
        # 检查权重限制并调整动作
        adjusted_action = self._adjust_action_by_weight_limits(action, current_market_data)
        
        # 执行交易
        transaction_amount = 0
        for code, ratio in adjusted_action.items():
            if code in current_market_data:
                price = current_market_data[code].get('close', 0)
                if price <= 0:
                    continue
                
                # 计算交易数量
                if ratio > 0:  # 买入
                    cash_to_use = self.portfolio.cash * ratio
                    shares_to_buy = cash_to_use / price
                    cost = cash_to_use * (1 + self.commission_rate + self.slippage_rate)
                    if cost <= self.portfolio.cash:
                        self.portfolio.buy(code, shares_to_buy, price)
                        transaction_amount += cash_to_use
                
                elif ratio < 0:  # 卖出
                    if code in self.portfolio.positions:
                        shares_to_sell = self.portfolio.positions[code] * abs(ratio)
                        self.portfolio.sell(code, shares_to_sell, price)
                        transaction_amount += shares_to_sell * price
        
        # 更新投资组合价值
        self.portfolio.update_value(current_market_data)
        
        # 获取新状态
        next_state = self._get_state()
        next_state['transaction_amount'] = transaction_amount
        
        # 计算奖励
        reward = self.reward_function.calculate(current_state, adjusted_action, next_state)
        
        # 更新历史记录
        self.history['portfolio_value'].append(self.portfolio.total_value)
        self.history['cash'].append(self.portfolio.cash)
        self.history['positions'].append(self.portfolio.positions.copy())
        self.history['actions'].append(adjusted_action)
        self.history['rewards'].append(reward)
        self.history['dates'].append(self.current_date)
        
        return next_state, reward, self.done, {}
    
    def _adjust_action_by_weight_limits(self, action: Dict[str, float], market_data: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """
        根据资产权重限制调整动作
        
        Args:
            action: 原始动作
            market_data: 当前市场数据
            
        Returns:
            调整后的动作
        """
        # 计算当前资产类型权重
        type_weights = self._calculate_type_weights(market_data)
        
        # 调整动作
        adjusted_action = {}
        for code, ratio in action.items():
            asset_type = self.asset_types.get(code, 'default')
            
            # 获取权重限制
            weight_limit = self.weight_limits.get(asset_type, self.default_weight_limit)
            min_weight, max_weight = weight_limit
            
            # 当前类型权重
            current_weight = type_weights.get(asset_type, 0.0)
            
            # 调整买入比例
            if ratio > 0:
                # 如果当前权重已经超过最大限制，不允许买入
                if current_weight >= max_weight:
                    adjusted_action[code] = 0.0
                else:
                    # 计算可买入的最大比例
                    max_buy_ratio = (max_weight - current_weight) / (1 - current_weight) if current_weight < 1 else 0
                    adjusted_action[code] = min(ratio, max_buy_ratio)
            
            # 调整卖出比例
            elif ratio < 0:
                # 如果当前权重已经低于最小限制，不允许卖出
                if current_weight <= min_weight:
                    adjusted_action[code] = 0.0
                else:
                    # 计算可卖出的最大比例
                    max_sell_ratio = (current_weight - min_weight) / current_weight if current_weight > 0 else 0
                    adjusted_action[code] = max(ratio, -max_sell_ratio)
            
            else:
                adjusted_action[code] = 0.0
        
        return adjusted_action
    
    def _calculate_type_weights(self, market_data: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """
        计算各资产类型的权重
        
        Args:
            market_data: 当前市场数据
            
        Returns:
            各资产类型的权重
        """
        type_values = {}
        total_value = self.portfolio.total_value
        
        # 计算各类型资产的价值
        for code, shares in self.portfolio.positions.items():
            if code in market_data:
                price = market_data[code].get('close', 0)
                value = shares * price
                
                asset_type = self.asset_types.get(code, 'default')
                if asset_type not in type_values:
                    type_values[asset_type] = 0
                
                type_values[asset_type] += value
        
        # 计算权重
        type_weights = {}
        if total_value > 0:
            for asset_type, value in type_values.items():
                type_weights[asset_type] = value / total_value
        
        return type_weights