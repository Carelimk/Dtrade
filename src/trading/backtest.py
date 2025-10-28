"""
回测系统模块
负责实现交易策略的历史回测功能
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Callable, Any, Tuple
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import os

from src.trading.order import Order, OrderType, OrderDirection, OrderStatus
from src.trading.execution import SimulatedExecutionHandler, ExecutionEngine
from src.trading.performance import PerformanceAnalyzer

# 配置日志
logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    回测引擎
    负责执行交易策略的历史回测
    """
    
    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        initial_capital: float = 1000000.0,
        commission: float = 0.0003,
        slippage: float = 0.0001,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        benchmark: Optional[str] = None
    ):
        """
        初始化回测引擎
        
        Args:
            data: 回测数据，格式为 {symbol: DataFrame}
            initial_capital: 初始资金
            commission: 手续费率
            slippage: 滑点率
            start_date: 回测开始日期，格式为 'YYYY-MM-DD'
            end_date: 回测结束日期，格式为 'YYYY-MM-DD'
            benchmark: 基准标的代码
        """
        self.data = data
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.start_date = pd.to_datetime(start_date) if start_date else None
        self.end_date = pd.to_datetime(end_date) if end_date else None
        self.benchmark = benchmark
        
        # 处理数据日期范围
        self._process_data()
        
        # 初始化模拟执行处理器和执行引擎
        self.execution_handler = SimulatedExecutionHandler(
            latency=0.0,
            slippage=slippage,
            fill_probability=1.0
        )
        self.execution_engine = ExecutionEngine(self.execution_handler)
        
        # 初始化回测状态
        self.reset()
    
    def _process_data(self) -> None:
        """
        处理回测数据
        - 确保所有数据都有相同的日期索引
        - 根据开始和结束日期过滤数据
        """
        # 确保所有数据都有日期索引
        for symbol, df in self.data.items():
            if not isinstance(df.index, pd.DatetimeIndex):
                if 'date' in df.columns:
                    df.set_index('date', inplace=True)
                elif 'datetime' in df.columns:
                    df.set_index('datetime', inplace=True)
                else:
                    raise ValueError(f"数据 {symbol} 没有日期列")
                
            # 确保索引已排序
            self.data[symbol] = df.sort_index()
        
        # 获取所有数据的日期范围
        all_dates = set()
        for df in self.data.values():
            all_dates.update(df.index.date)
        
        self.all_dates = sorted(all_dates)
        
        # 根据开始和结束日期过滤
        if self.start_date:
            self.all_dates = [d for d in self.all_dates if d >= self.start_date.date()]
        if self.end_date:
            self.all_dates = [d for d in self.all_dates if d <= self.end_date.date()]
            
        if not self.all_dates:
            raise ValueError("过滤后没有可用的回测日期")
            
        logger.info(f"回测日期范围: {self.all_dates[0]} 至 {self.all_dates[-1]}, 共 {len(self.all_dates)} 个交易日")
    
    def reset(self) -> None:
        """
        重置回测状态
        """
        # 回测状态
        self.current_date_idx = 0
        self.current_date = self.all_dates[0]
        self.portfolio = {
            'cash': self.initial_capital,
            'positions': {},  # {symbol: {'quantity': 数量, 'avg_price': 平均价格}}
            'equity': self.initial_capital
        }
        
        # 回测结果
        self.equity_curve = []
        self.position_history = []
        self.trade_history = []
        self.order_history = []
        
        # 重置执行引擎
        self.execution_handler = SimulatedExecutionHandler(
            latency=0.0,
            slippage=self.slippage,
            fill_probability=1.0
        )
        self.execution_engine = ExecutionEngine(self.execution_handler)
        
        # 注册订单回调
        self.execution_engine.callbacks = {'*': [self._on_order_update]}
        
        logger.info(f"回测引擎已重置，初始资金: {self.initial_capital}")
    
    def run(self, strategy_func: Callable[[datetime, Dict[str, pd.DataFrame], Dict], List[Order]]) -> Dict:
        """
        运行回测
        
        Args:
            strategy_func: 策略函数，接收当前日期、市场数据和投资组合状态，返回订单列表
            
        Returns:
            Dict: 回测结果
        """
        logger.info(f"开始回测，策略: {strategy_func.__name__}")
        
        # 重置回测状态
        self.reset()
        
        # 遍历每个交易日
        for date_idx, current_date in enumerate(self.all_dates):
            self.current_date_idx = date_idx
            self.current_date = current_date
            
            # 获取当前日期的市场数据
            current_data = self._get_current_data()
            
            # 更新模拟执行处理器的市场数据
            self._update_market_data(current_data)
            
            # 调用策略函数生成订单
            orders = strategy_func(
                pd.Timestamp(current_date),
                current_data,
                self.portfolio
            )
            
            # 提交订单
            for order in orders:
                self.execution_engine.submit_order(order)
            
            # 更新投资组合状态
            self._update_portfolio()
            
            # 记录投资组合状态
            self._record_portfolio_state()
            
            # 日志输出
            if date_idx % 20 == 0 or date_idx == len(self.all_dates) - 1:
                logger.info(f"回测进度: {date_idx + 1}/{len(self.all_dates)}, "
                           f"日期: {current_date}, 净值: {self.portfolio['equity']:.2f}")
        
        # 计算回测结果
        results = self._calculate_results()
        
        logger.info(f"回测完成，最终净值: {results['final_equity']:.2f}, "
                   f"总收益率: {results['total_return'] * 100:.2f}%")
        
        return results
    
    def _get_current_data(self) -> Dict[str, pd.DataFrame]:
        """
        获取当前日期的市场数据
        
        Returns:
            Dict[str, pd.DataFrame]: 当前日期的市场数据
        """
        current_data = {}
        
        for symbol, df in self.data.items():
            # 获取当前日期之前的所有数据（包括当前日期）
            mask = df.index.date <= self.current_date
            if mask.any():
                current_data[symbol] = df[mask].copy()
        
        return current_data
    
    def _update_market_data(self, current_data: Dict[str, pd.DataFrame]) -> None:
        """
        更新模拟执行处理器的市场数据
        
        Args:
            current_data: 当前市场数据
        """
        market_data = {}
        
        for symbol, df in current_data.items():
            if df.empty:
                continue
                
            # 获取最新行
            latest_row = df.iloc[-1]
            
            # 构建价格数据
            price_data = {}
            
            # 常见价格字段映射
            price_fields = {
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'ask': 'ask',
                'bid': 'bid',
                'volume': 'volume'
            }
            
            for field, key in price_fields.items():
                if field in latest_row:
                    price_data[key] = latest_row[field]
            
            # 确保至少有收盘价
            if 'close' not in price_data and len(latest_row) > 0:
                # 如果没有明确的收盘价，使用第一个数值列
                for col, value in latest_row.items():
                    if isinstance(value, (int, float)) and not pd.isna(value):
                        price_data['close'] = value
                        break
            
            if price_data:
                market_data[symbol] = price_data
        
        # 更新执行处理器的市场数据
        self.execution_handler.set_market_data(market_data)
    
    def _update_portfolio(self) -> None:
        """
        更新投资组合状态
        - 处理已成交的订单
        - 更新持仓市值
        - 计算总资产
        """
        # 获取所有订单
        all_orders = list(self.execution_engine.orders.values())
        
        # 处理已成交的订单
        filled_orders = [order for order in all_orders 
                        if order.status == OrderStatus.FILLED 
                        and order.filled_time.date() == self.current_date]
        
        for order in filled_orders:
            self._process_filled_order(order)
        
        # 更新持仓市值
        total_position_value = 0.0
        
        for symbol, position in self.portfolio['positions'].items():
            # 获取当前价格
            current_price = self._get_current_price(symbol)
            
            if current_price:
                # 更新持仓市值
                position['market_value'] = position['quantity'] * current_price
                position['current_price'] = current_price
                position['profit_loss'] = position['market_value'] - position['quantity'] * position['avg_price']
                position['profit_loss_pct'] = position['profit_loss'] / (position['quantity'] * position['avg_price']) if position['quantity'] > 0 else 0.0
                
                total_position_value += position['market_value']
        
        # 更新总资产
        self.portfolio['equity'] = self.portfolio['cash'] + total_position_value
    
    def _process_filled_order(self, order: Order) -> None:
        """
        处理已成交的订单
        
        Args:
            order: 已成交的订单
        """
        symbol = order.symbol
        quantity = order.filled_quantity
        price = order.avg_fill_price
        
        # 计算交易成本
        cost = quantity * price
        commission = cost * self.commission
        
        # 更新现金
        if order.direction == OrderDirection.BUY:
            self.portfolio['cash'] -= (cost + commission)
        else:  # SELL
            self.portfolio['cash'] += (cost - commission)
        
        # 更新持仓
        if symbol not in self.portfolio['positions']:
            self.portfolio['positions'][symbol] = {
                'quantity': 0,
                'avg_price': 0.0,
                'market_value': 0.0,
                'current_price': 0.0,
                'profit_loss': 0.0,
                'profit_loss_pct': 0.0
            }
        
        position = self.portfolio['positions'][symbol]
        
        if order.direction == OrderDirection.BUY:
            # 买入，更新平均价格
            new_quantity = position['quantity'] + quantity
            new_avg_price = ((position['quantity'] * position['avg_price']) + cost) / new_quantity if new_quantity > 0 else 0.0
            
            position['quantity'] = new_quantity
            position['avg_price'] = new_avg_price
        else:  # SELL
            # 卖出，减少持仓
            position['quantity'] -= quantity
            
            # 如果持仓为0，重置平均价格
            if position['quantity'] <= 0:
                position['quantity'] = 0
                position['avg_price'] = 0.0
        
        # 记录交易
        trade = {
            'date': pd.Timestamp(self.current_date),
            'symbol': symbol,
            'direction': order.direction.value,
            'quantity': quantity,
            'price': price,
            'commission': commission,
            'order_id': order.order_id
        }
        
        self.trade_history.append(trade)
        
        logger.debug(f"处理成交订单: {order.order_id}, {symbol}, {order.direction.value}, "
                    f"{quantity} @ {price}, 佣金: {commission:.2f}")
    
    def _get_current_price(self, symbol: str) -> Optional[float]:
        """
        获取当前价格
        
        Args:
            symbol: 交易标的代码
            
        Returns:
            Optional[float]: 当前价格，如果不存在则返回None
        """
        if symbol in self.execution_handler.market_data:
            market_data = self.execution_handler.market_data[symbol]
            
            # 优先使用收盘价
            if 'close' in market_data:
                return market_data['close']
            
            # 其次使用中间价
            if 'ask' in market_data and 'bid' in market_data:
                return (market_data['ask'] + market_data['bid']) / 2
            
            # 最后使用任何可用价格
            for price_type in ['ask', 'bid', 'open', 'high', 'low']:
                if price_type in market_data:
                    return market_data[price_type]
        
        return None
    
    def _record_portfolio_state(self) -> None:
        """
        记录投资组合状态
        """
        # 记录权益曲线
        equity_point = {
            'date': pd.Timestamp(self.current_date),
            'equity': self.portfolio['equity'],
            'cash': self.portfolio['cash']
        }
        
        self.equity_curve.append(equity_point)
        
        # 记录持仓历史
        for symbol, position in self.portfolio['positions'].items():
            if position['quantity'] > 0:
                position_point = {
                    'date': pd.Timestamp(self.current_date),
                    'symbol': symbol,
                    'quantity': position['quantity'],
                    'avg_price': position['avg_price'],
                    'market_value': position['market_value'],
                    'current_price': position['current_price']
                }
                
                self.position_history.append(position_point)
        
        # 记录订单历史
        for order in self.execution_engine.orders.values():
            if order not in self.order_history:
                self.order_history.append(order)
    
    def _on_order_update(self, order: Order) -> None:
        """
        订单状态更新回调
        
        Args:
            order: 更新的订单
        """
        # 记录订单状态变化
        logger.debug(f"订单状态更新: {order.order_id}, {order.symbol}, {order.status.value}")
    
    def _calculate_results(self) -> Dict:
        """
        计算回测结果
        
        Returns:
            Dict: 回测结果
        """
        # 创建权益曲线DataFrame
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('date', inplace=True)
        
        # 创建交易历史DataFrame
        trades_df = pd.DataFrame(self.trade_history) if self.trade_history else pd.DataFrame()
        
        # 创建持仓历史DataFrame
        positions_df = pd.DataFrame(self.position_history) if self.position_history else pd.DataFrame()
        
        # 计算基准收益率（如果有基准）
        benchmark_returns = None
        if self.benchmark and self.benchmark in self.data:
            benchmark_data = self.data[self.benchmark]
            benchmark_data = benchmark_data[benchmark_data.index.date.isin(self.all_dates)]
            if 'close' in benchmark_data.columns and len(benchmark_data) > 1:
                benchmark_returns = benchmark_data['close'].pct_change().fillna(0)
        
        # 使用性能分析器计算详细指标
        analyzer = PerformanceAnalyzer(
            equity_df=equity_df,
            trades_df=trades_df,
            benchmark_returns=benchmark_returns
        )
        
        performance_metrics = analyzer.calculate_metrics()
        
        # 构建回测结果
        results = {
            'equity_curve': equity_df,
            'trades': trades_df,
            'positions': positions_df,
            'performance': performance_metrics,
            'initial_capital': self.initial_capital,
            'final_equity': self.portfolio['equity'],
            'total_return': (self.portfolio['equity'] / self.initial_capital) - 1,
            'start_date': self.all_dates[0],
            'end_date': self.all_dates[-1],
            'duration': len(self.all_dates)
        }
        
        return results
    
    def plot_results(self, results: Dict = None, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        绘制回测结果图表
        
        Args:
            results: 回测结果，如果为None则使用最近一次回测结果
            figsize: 图表大小
        """
        if results is None:
            # 计算最近一次回测结果
            results = self._calculate_results()
        
        equity_curve = results['equity_curve']
        performance = results['performance']
        
        # 设置绘图风格
        sns.set(style="whitegrid")
        
        # 创建图表
        fig, axes = plt.subplots(3, 1, figsize=figsize, gridspec_kw={'height_ratios': [3, 1, 1]})
        
        # 绘制权益曲线
        equity_curve['equity'].plot(ax=axes[0], color='blue', label='Portfolio Equity')
        
        # 绘制基准（如果有）
        if 'benchmark_equity' in equity_curve.columns:
            equity_curve['benchmark_equity'].plot(ax=axes[0], color='gray', alpha=0.7, label='Benchmark')
        
        # 绘制回撤
        if 'drawdown' in equity_curve.columns:
            drawdown_axis = axes[0].twinx()
            equity_curve['drawdown'].plot(ax=drawdown_axis, color='red', alpha=0.5, label='Drawdown')
            drawdown_axis.set_ylabel('Drawdown (%)')
            drawdown_axis.invert_yaxis()
        
        axes[0].set_title('Backtest Results')
        axes[0].set_ylabel('Portfolio Value')
        axes[0].legend()
        
        # 绘制每日收益率
        if 'daily_returns' in equity_curve.columns:
            equity_curve['daily_returns'].plot(ax=axes[1], kind='bar', color='green', alpha=0.5)
            axes[1].set_title('Daily Returns')
            axes[1].set_ylabel('Return (%)')
        
        # 绘制交易
        if 'trades' in results and not results['trades'].empty:
            trades = results['trades']
            buy_trades = trades[trades['direction'] == 'BUY']
            sell_trades = trades[trades['direction'] == 'SELL']
            
            if not buy_trades.empty:
                axes[2].scatter(buy_trades['date'], buy_trades['price'], 
                               marker='^', color='green', label='Buy', alpha=0.7)
            
            if not sell_trades.empty:
                axes[2].scatter(sell_trades['date'], sell_trades['price'], 
                               marker='v', color='red', label='Sell', alpha=0.7)
            
            axes[2].set_title('Trades')
            axes[2].set_ylabel('Price')
            axes[2].legend()
        
        # 添加性能指标文本
        metrics_text = (
            f"Total Return: {performance['total_return']:.2%}\n"
            f"Annual Return: {performance['annual_return']:.2%}\n"
            f"Sharpe Ratio: {performance['sharpe_ratio']:.2f}\n"
            f"Max Drawdown: {performance['max_drawdown']:.2%}\n"
            f"Win Rate: {performance['win_rate']:.2%}\n"
            f"Profit Factor: {performance['profit_factor']:.2f}"
        )
        
        plt.figtext(0.01, 0.01, metrics_text, fontsize=10, 
                   bbox=dict(facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, results: Dict, output_dir: str) -> None:
        """
        保存回测结果
        
        Args:
            results: 回测结果
            output_dir: 输出目录
        """
        # 创建输出目录
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存权益曲线
        if 'equity_curve' in results and not results['equity_curve'].empty:
            results['equity_curve'].to_csv(output_path / 'equity_curve.csv')
        
        # 保存交易记录
        if 'trades' in results and not results['trades'].empty:
            results['trades'].to_csv(output_path / 'trades.csv')
        
        # 保存持仓记录
        if 'positions' in results and not results['positions'].empty:
            results['positions'].to_csv(output_path / 'positions.csv')
        
        # 保存性能指标
        if 'performance' in results:
            with open(output_path / 'performance.json', 'w') as f:
                json.dump(results['performance'], f, indent=4)
        
        # 保存回测配置
        config = {
            'initial_capital': self.initial_capital,
            'commission': self.commission,
            'slippage': self.slippage,
            'start_date': str(self.all_dates[0]),
            'end_date': str(self.all_dates[-1]),
            'benchmark': self.benchmark,
            'symbols': list(self.data.keys())
        }
        
        with open(output_path / 'config.json', 'w') as f:
            json.dump(config, f, indent=4)
        
        # 保存回测结果图表
        plt.figure(figsize=(12, 8))
        self.plot_results(results)
        plt.savefig(output_path / 'results.png')
        plt.close()
        
        logger.info(f"回测结果已保存至 {output_path}")


class StrategyBacktester:
    """
    策略回测器
    用于回测交易策略
    """
    
    def __init__(
        self,
        strategy_class: Any,
        data_loader: Callable[..., Dict[str, pd.DataFrame]],
        **backtest_params
    ):
        """
        初始化策略回测器
        
        Args:
            strategy_class: 策略类
            data_loader: 数据加载函数
            **backtest_params: 回测参数
        """
        self.strategy_class = strategy_class
        self.data_loader = data_loader
        self.backtest_params = backtest_params
    
    def run(self, strategy_params: Dict = None, **kwargs) -> Dict:
        """
        运行回测
        
        Args:
            strategy_params: 策略参数
            **kwargs: 其他参数
            
        Returns:
            Dict: 回测结果
        """
        # 加载数据
        data = self.data_loader(**kwargs)
        
        # 创建回测引擎
        backtest_engine = BacktestEngine(
            data=data,
            **self.backtest_params
        )
        
        # 创建策略实例
        strategy = self.strategy_class(**(strategy_params or {}))
        
        # 定义策略函数
        def strategy_func(date, market_data, portfolio):
            return strategy.generate_orders(date, market_data, portfolio)
        
        # 运行回测
        results = backtest_engine.run(strategy_func)
        
        return results, backtest_engine