"""
投资组合状态表示，管理投资组合的现金和持仓
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Union, Optional

class PortfolioState:
    """
    投资组合状态类，管理投资组合的现金和持仓
    """
    
    def __init__(self, 
                 initial_cash: float = 1000000.0, 
                 positions: Optional[Dict[str, float]] = None,
                 transaction_cost_rate: float = 0.001):
        """
        初始化投资组合状态
        
        Args:
            initial_cash: 初始现金
            positions: 初始持仓，格式为 {股票代码: 持仓数量}
            transaction_cost_rate: 交易成本率
        """
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions = positions or {}
        self.transaction_cost_rate = transaction_cost_rate
        
        # 交易历史记录
        self.transaction_history = []
        
        # 投资组合价值历史
        self.portfolio_value_history = []
        
        # 当前日期
        self.current_date = None
    
    def reset(self) -> None:
        """
        重置投资组合状态
        """
        self.cash = self.initial_cash
        self.positions = {}
        self.transaction_history = []
        self.portfolio_value_history = []
        self.current_date = None
    
    def update(self, date: pd.Timestamp, prices: Dict[str, float]) -> None:
        """
        更新投资组合状态
        
        Args:
            date: 当前日期
            prices: 当前价格，格式为 {股票代码: 价格}
        """
        self.current_date = date
        
        # 计算当前投资组合价值
        portfolio_value = self.get_portfolio_value(prices)
        
        # 记录投资组合价值历史
        self.portfolio_value_history.append({
            'date': date,
            'cash': self.cash,
            'positions_value': portfolio_value - self.cash,
            'total_value': portfolio_value
        })
    
    def get_portfolio_value(self, prices: Dict[str, float]) -> float:
        """
        计算当前投资组合价值
        
        Args:
            prices: 当前价格，格式为 {股票代码: 价格}
            
        Returns:
            投资组合总价值
        """
        # 现金价值
        value = self.cash
        
        # 加上持仓价值
        for stock_code, shares in self.positions.items():
            if stock_code in prices:
                value += shares * prices[stock_code]
        
        return value
    
    def execute_trades(self, trades: Dict[str, float], prices: Dict[str, float]) -> Dict[str, Any]:
        """
        执行交易
        
        Args:
            trades: 交易指令，格式为 {股票代码: 交易数量}，正数表示买入，负数表示卖出
            prices: 当前价格，格式为 {股票代码: 价格}
            
        Returns:
            交易结果，包含成功与否、错误信息等
        """
        if not self.current_date:
            return {'success': False, 'error': '未设置当前日期'}
        
        # 记录交易前的现金和持仓
        pre_cash = self.cash
        pre_positions = self.positions.copy()
        
        # 交易结果
        results = {'success': True, 'trades': {}, 'costs': 0.0}
        
        # 执行交易
        for stock_code, shares in trades.items():
            if stock_code not in prices:
                results['success'] = False
                results['error'] = f'股票 {stock_code} 没有价格信息'
                
                # 回滚交易
                self.cash = pre_cash
                self.positions = pre_positions
                return results
            
            # 计算交易成本
            price = prices[stock_code]
            cost = abs(shares * price * self.transaction_cost_rate)
            
            # 计算交易金额
            amount = shares * price + cost
            
            # 检查是否有足够的现金（买入）或股票（卖出）
            if shares > 0 and amount > self.cash:
                # 资金不足，调整买入数量
                affordable_shares = int((self.cash / price) / (1 + self.transaction_cost_rate))
                if affordable_shares <= 0:
                    results['trades'][stock_code] = {'requested': shares, 'executed': 0, 'reason': '资金不足'}
                    continue
                
                shares = affordable_shares
                amount = shares * price + abs(shares * price * self.transaction_cost_rate)
                results['trades'][stock_code] = {'requested': trades[stock_code], 'executed': shares, 'reason': '资金不足，部分执行'}
            elif shares < 0 and abs(shares) > self.positions.get(stock_code, 0):
                # 持仓不足，调整卖出数量
                available_shares = self.positions.get(stock_code, 0)
                if available_shares <= 0:
                    results['trades'][stock_code] = {'requested': shares, 'executed': 0, 'reason': '持仓不足'}
                    continue
                
                shares = -available_shares
                amount = shares * price + abs(shares * price * self.transaction_cost_rate)
                results['trades'][stock_code] = {'requested': trades[stock_code], 'executed': shares, 'reason': '持仓不足，部分执行'}
            else:
                results['trades'][stock_code] = {'requested': shares, 'executed': shares, 'reason': '完全执行'}
            
            # 更新现金
            self.cash -= shares * price
            
            # 更新持仓
            if stock_code not in self.positions:
                self.positions[stock_code] = 0
            self.positions[stock_code] += shares
            
            # 如果持仓为0，则删除该股票
            if self.positions[stock_code] == 0:
                del self.positions[stock_code]
            
            # 扣除交易成本
            self.cash -= cost
            results['costs'] += cost
            
            # 记录交易
            self.transaction_history.append({
                'date': self.current_date,
                'stock_code': stock_code,
                'shares': shares,
                'price': price,
                'cost': cost,
                'amount': amount,
                'cash_after': self.cash
            })
        
        return results
    
    def get_state_vector(self, stock_codes: List[str], prices: Dict[str, float]) -> np.ndarray:
        """
        获取投资组合状态向量，用于模型输入
        
        Args:
            stock_codes: 股票代码列表
            prices: 当前价格，格式为 {股票代码: 价格}
            
        Returns:
            投资组合状态向量
        """
        # 计算总价值
        total_value = self.get_portfolio_value(prices)
        
        # 现金占比
        cash_ratio = self.cash / total_value if total_value > 0 else 0
        
        # 各股票持仓占比
        position_ratios = []
        for code in stock_codes:
            shares = self.positions.get(code, 0)
            price = prices.get(code, 0)
            value = shares * price
            ratio = value / total_value if total_value > 0 else 0
            position_ratios.append(ratio)
        
        # 组合状态向量 [现金占比, 股票1占比, 股票2占比, ...]
        state_vector = np.array([cash_ratio] + position_ratios)
        
        return state_vector
    
    def get_history_dataframe(self) -> pd.DataFrame:
        """
        获取投资组合价值历史数据框
        
        Returns:
            投资组合价值历史数据框
        """
        return pd.DataFrame(self.portfolio_value_history)
    
    def get_transaction_dataframe(self) -> pd.DataFrame:
        """
        获取交易历史数据框
        
        Returns:
            交易历史数据框
        """
        return pd.DataFrame(self.transaction_history)
    
    def get_performance_metrics(self) -> Dict[str, float]:
        """
        计算投资组合性能指标
        
        Returns:
            性能指标，包含年化收益率、最大回撤等
        """
        if not self.portfolio_value_history:
            return {}
        
        # 提取日期和总价值
        df = pd.DataFrame(self.portfolio_value_history)
        
        # 计算日收益率
        df['daily_return'] = df['total_value'].pct_change()
        
        # 计算累积收益率
        initial_value = df['total_value'].iloc[0]
        final_value = df['total_value'].iloc[-1]
        total_return = (final_value / initial_value) - 1
        
        # 计算年化收益率
        days = (df['date'].iloc[-1] - df['date'].iloc[0]).days
        annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        
        # 计算最大回撤
        df['cummax'] = df['total_value'].cummax()
        df['drawdown'] = (df['total_value'] - df['cummax']) / df['cummax']
        max_drawdown = df['drawdown'].min()
        
        # 计算夏普比率
        risk_free_rate = 0.03  # 假设无风险利率为3%
        excess_return = df['daily_return'] - risk_free_rate / 365
        sharpe_ratio = excess_return.mean() / df['daily_return'].std() * np.sqrt(252) if df['daily_return'].std() > 0 else 0
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio
        }