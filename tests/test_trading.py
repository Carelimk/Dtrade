"""
交易模块单元测试
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch
import os
import tempfile
import shutil

from src.trading.order import Order, OrderType, OrderDirection, OrderStatus
from src.trading.execution import ExecutionHandler, ExecutionEngine, SimulatedExecutionHandler
from src.trading.backtest import BacktestEngine, StrategyBacktester
from src.trading.performance import PerformanceAnalyzer


class TestOrder(unittest.TestCase):
    """测试订单类"""
    
    def test_order_creation(self):
        """测试订单创建"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        self.assertEqual(order.order_id, "test_order")
        self.assertEqual(order.symbol, "AAPL")
        self.assertEqual(order.order_type, OrderType.MARKET)
        self.assertEqual(order.direction, OrderDirection.BUY)
        self.assertEqual(order.quantity, 100)
        self.assertEqual(order.price, 150.0)
        self.assertEqual(order.status, OrderStatus.PENDING)
    
    def test_order_update(self):
        """测试订单更新"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        # 更新订单状态
        order.update(status=OrderStatus.FILLED, filled_price=151.0)
        
        self.assertEqual(order.status, OrderStatus.FILLED)
        self.assertEqual(order.filled_price, 151.0)
        self.assertIsNotNone(order.filled_time)
    
    def test_order_cancel(self):
        """测试订单取消"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        # 取消订单
        order.cancel()
        
        self.assertEqual(order.status, OrderStatus.CANCELLED)
    
    def test_order_to_dict(self):
        """测试订单转字典"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        order_dict = order.to_dict()
        
        self.assertEqual(order_dict["order_id"], "test_order")
        self.assertEqual(order_dict["symbol"], "AAPL")
        self.assertEqual(order_dict["order_type"], OrderType.MARKET.value)
        self.assertEqual(order_dict["direction"], OrderDirection.BUY.value)
        self.assertEqual(order_dict["quantity"], 100)
        self.assertEqual(order_dict["price"], 150.0)
        self.assertEqual(order_dict["status"], OrderStatus.PENDING.value)
    
    def test_order_from_dict(self):
        """测试从字典创建订单"""
        order_dict = {
            "order_id": "test_order",
            "symbol": "AAPL",
            "order_type": OrderType.MARKET.value,
            "direction": OrderDirection.BUY.value,
            "quantity": 100,
            "price": 150.0,
            "status": OrderStatus.PENDING.value,
            "create_time": datetime.now().isoformat(),
        }
        
        order = Order.from_dict(order_dict)
        
        self.assertEqual(order.order_id, "test_order")
        self.assertEqual(order.symbol, "AAPL")
        self.assertEqual(order.order_type, OrderType.MARKET)
        self.assertEqual(order.direction, OrderDirection.BUY)
        self.assertEqual(order.quantity, 100)
        self.assertEqual(order.price, 150.0)
        self.assertEqual(order.status, OrderStatus.PENDING)


class TestExecutionEngine(unittest.TestCase):
    """测试执行引擎"""
    
    def setUp(self):
        """测试前准备"""
        self.execution_handler = MagicMock(spec=ExecutionHandler)
        self.execution_engine = ExecutionEngine(self.execution_handler)
    
    def test_submit_order(self):
        """测试提交订单"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        # 提交订单
        self.execution_engine.submit_order(order)
        
        # 验证订单已添加到引擎
        self.assertIn(order.order_id, self.execution_engine.orders)
        self.assertEqual(self.execution_engine.orders[order.order_id], order)
        
        # 验证执行处理器的方法被调用
        self.execution_handler.process_order.assert_called_once_with(order)
    
    def test_cancel_order(self):
        """测试取消订单"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        # 提交订单
        self.execution_engine.submit_order(order)
        
        # 取消订单
        self.execution_engine.cancel_order(order.order_id)
        
        # 验证订单状态
        self.assertEqual(order.status, OrderStatus.CANCELLED)
        
        # 验证执行处理器的方法被调用
        self.execution_handler.cancel_order.assert_called_once_with(order)
    
    def test_get_order(self):
        """测试获取订单"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        # 提交订单
        self.execution_engine.submit_order(order)
        
        # 获取订单
        retrieved_order = self.execution_engine.get_order(order.order_id)
        
        # 验证获取的订单
        self.assertEqual(retrieved_order, order)
    
    def test_update_order(self):
        """测试更新订单"""
        order = Order(
            order_id="test_order",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.BUY,
            quantity=100,
            price=150.0
        )
        
        # 提交订单
        self.execution_engine.submit_order(order)
        
        # 注册回调
        callback_called = False
        def order_callback(updated_order):
            nonlocal callback_called
            callback_called = True
            self.assertEqual(updated_order.status, OrderStatus.FILLED)
        
        self.execution_engine.register_callback(order.order_id, order_callback)
        
        # 更新订单
        self.execution_engine.update_order(
            order.order_id,
            status=OrderStatus.FILLED,
            filled_price=151.0
        )
        
        # 验证订单状态
        self.assertEqual(order.status, OrderStatus.FILLED)
        self.assertEqual(order.filled_price, 151.0)
        
        # 验证回调被调用
        self.assertTrue(callback_called)


class TestSimulatedExecutionHandler(unittest.TestCase):
    """测试模拟执行处理器"""
    
    def setUp(self):
        """测试前准备"""
        self.execution_handler = SimulatedExecutionHandler(
            latency=0.0,
            slippage=0.001,
            fill_probability=1.0
        )
        
        # 设置市场数据
        market_data = {
            "AAPL": {
                "open": 150.0,
                "high": 155.0,
                "low": 149.0,
                "close": 152.0,
                "bid": 151.8,
                "ask": 152.2,
                "volume": 1000000
            }
        }
        self.execution_handler.set_market_data(market_data)
    
    def test_process_market_order(self):
        """测试处理市价单"""
        # 创建市价买单
        buy_order = Order(
            order_id="test_buy",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.BUY,
            quantity=100,
            price=None
        )
        
        # 处理订单
        self.execution_handler.process_order(buy_order)
        
        # 验证订单状态
        self.assertEqual(buy_order.status, OrderStatus.FILLED)
        self.assertAlmostEqual(buy_order.filled_price, 152.2 * 1.001, places=2)  # 考虑滑点
        
        # 创建市价卖单
        sell_order = Order(
            order_id="test_sell",
            symbol="AAPL",
            order_type=OrderType.MARKET,
            direction=OrderDirection.SELL,
            quantity=100,
            price=None
        )
        
        # 处理订单
        self.execution_handler.process_order(sell_order)
        
        # 验证订单状态
        self.assertEqual(sell_order.status, OrderStatus.FILLED)
        self.assertAlmostEqual(sell_order.filled_price, 151.8 * 0.999, places=2)  # 考虑滑点
    
    def test_process_limit_order(self):
        """测试处理限价单"""
        # 创建限价买单（价格低于市场价）
        buy_order = Order(
            order_id="test_buy",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            direction=OrderDirection.BUY,
            quantity=100,
            price=151.0
        )
        
        # 处理订单
        self.execution_handler.process_order(buy_order)
        
        # 验证订单状态（应该是未成交）
        self.assertEqual(buy_order.status, OrderStatus.PENDING)
        
        # 创建限价买单（价格高于市场价）
        buy_order_high = Order(
            order_id="test_buy_high",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            direction=OrderDirection.BUY,
            quantity=100,
            price=153.0
        )
        
        # 处理订单
        self.execution_handler.process_order(buy_order_high)
        
        # 验证订单状态（应该是已成交）
        self.assertEqual(buy_order_high.status, OrderStatus.FILLED)
        self.assertAlmostEqual(buy_order_high.filled_price, 152.2 * 1.001, places=2)  # 考虑滑点
    
    def test_process_stop_order(self):
        """测试处理止损单"""
        # 创建止损买单（触发价格低于市场价）
        buy_order = Order(
            order_id="test_buy",
            symbol="AAPL",
            order_type=OrderType.STOP,
            direction=OrderDirection.BUY,
            quantity=100,
            price=151.0,
            stop_price=151.0
        )
        
        # 处理订单
        self.execution_handler.process_order(buy_order)
        
        # 验证订单状态（应该是已成交）
        self.assertEqual(buy_order.status, OrderStatus.FILLED)
        
        # 创建止损卖单（触发价格高于市场价）
        sell_order = Order(
            order_id="test_sell",
            symbol="AAPL",
            order_type=OrderType.STOP,
            direction=OrderDirection.SELL,
            quantity=100,
            price=153.0,
            stop_price=153.0
        )
        
        # 处理订单
        self.execution_handler.process_order(sell_order)
        
        # 验证订单状态（应该是未成交）
        self.assertEqual(sell_order.status, OrderStatus.PENDING)


class TestBacktestEngine(unittest.TestCase):
    """测试回测引擎"""
    
    def setUp(self):
        """测试前准备"""
        # 创建测试数据
        dates = pd.date_range(start='2023-01-01', end='2023-01-10')
        data = {
            'AAPL': pd.DataFrame({
                'open': np.random.uniform(150, 160, len(dates)),
                'high': np.random.uniform(155, 165, len(dates)),
                'low': np.random.uniform(145, 155, len(dates)),
                'close': np.random.uniform(150, 160, len(dates)),
                'volume': np.random.randint(1000000, 5000000, len(dates))
            }, index=dates),
            'MSFT': pd.DataFrame({
                'open': np.random.uniform(250, 260, len(dates)),
                'high': np.random.uniform(255, 265, len(dates)),
                'low': np.random.uniform(245, 255, len(dates)),
                'close': np.random.uniform(250, 260, len(dates)),
                'volume': np.random.randint(1000000, 5000000, len(dates))
            }, index=dates)
        }
        
        self.backtest_engine = BacktestEngine(
            data=data,
            initial_capital=100000.0,
            commission=0.001,
            slippage=0.001
        )
    
    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.backtest_engine.initial_capital, 100000.0)
        self.assertEqual(self.backtest_engine.commission, 0.001)
        self.assertEqual(self.backtest_engine.slippage, 0.001)
        self.assertEqual(len(self.backtest_engine.all_dates), 10)
        self.assertEqual(self.backtest_engine.portfolio['cash'], 100000.0)
        self.assertEqual(self.backtest_engine.portfolio['equity'], 100000.0)
    
    def test_run_backtest(self):
        """测试运行回测"""
        # 定义简单策略函数
        def simple_strategy(date, market_data, portfolio):
            # 第一天买入AAPL
            if date.date() == pd.Timestamp('2023-01-01').date():
                return [Order(
                    order_id=f"buy_aapl_{date}",
                    symbol="AAPL",
                    order_type=OrderType.MARKET,
                    direction=OrderDirection.BUY,
                    quantity=100,
                    price=None
                )]
            # 最后一天卖出AAPL
            elif date.date() == pd.Timestamp('2023-01-10').date():
                if 'AAPL' in portfolio['positions']:
                    return [Order(
                        order_id=f"sell_aapl_{date}",
                        symbol="AAPL",
                        order_type=OrderType.MARKET,
                        direction=OrderDirection.SELL,
                        quantity=portfolio['positions']['AAPL']['quantity'],
                        price=None
                    )]
            return []
        
        # 运行回测
        results = self.backtest_engine.run(simple_strategy)
        
        # 验证回测结果
        self.assertIn('final_equity', results)
        self.assertIn('total_return', results)
        self.assertIn('annual_return', results)
        self.assertIn('sharpe_ratio', results)
        self.assertIn('max_drawdown', results)
        self.assertIn('trade_count', results)
        
        # 验证交易历史
        self.assertEqual(len(self.backtest_engine.trade_history), 2)  # 买入和卖出
        
        # 验证最终资金
        self.assertNotEqual(self.backtest_engine.portfolio['cash'], 100000.0)  # 应该有变化


class TestPerformanceAnalyzer(unittest.TestCase):
    """测试绩效分析器"""
    
    def setUp(self):
        """测试前准备"""
        # 创建测试数据
        dates = pd.date_range(start='2023-01-01', end='2023-01-31')
        np.random.seed(42)  # 固定随机种子以获得可重复的结果
        
        # 创建权益曲线数据
        equity = 100000.0
        equity_curve = [equity]
        for _ in range(1, len(dates)):
            change = np.random.normal(0.001, 0.01)  # 每日收益率均值0.1%，标准差1%
            equity *= (1 + change)
            equity_curve.append(equity)
        
        self.equity_data = pd.DataFrame({
            'equity': equity_curve,
            'benchmark': np.array(equity_curve) * np.random.uniform(0.8, 1.2, len(equity_curve))
        }, index=dates)
        
        # 创建交易记录
        self.trades = pd.DataFrame({
            'entry_time': pd.date_range(start='2023-01-02', periods=10, freq='2D'),
            'exit_time': pd.date_range(start='2023-01-03', periods=10, freq='2D'),
            'symbol': ['AAPL'] * 5 + ['MSFT'] * 5,
            'direction': [1, -1, 1, -1, 1, -1, 1, -1, 1, -1],  # 1表示多头，-1表示空头
            'entry_price': np.random.uniform(150, 160, 10),
            'exit_price': np.random.uniform(150, 160, 10),
            'quantity': np.random.randint(10, 100, 10),
            'pnl': np.random.uniform(-1000, 1000, 10),
            'return': np.random.uniform(-0.05, 0.05, 10)
        })
        
        self.analyzer = PerformanceAnalyzer(self.equity_data, self.trades)
    
    def test_calculate_returns(self):
        """测试计算收益率"""
        returns = self.analyzer.calculate_returns()
        
        self.assertIsInstance(returns, pd.DataFrame)
        self.assertIn('daily_return', returns.columns)
        self.assertIn('cumulative_return', returns.columns)
        self.assertEqual(len(returns), len(self.equity_data))
    
    def test_calculate_drawdown(self):
        """测试计算回撤"""
        drawdown = self.analyzer.calculate_drawdown()
        
        self.assertIsInstance(drawdown, pd.DataFrame)
        self.assertIn('drawdown', drawdown.columns)
        self.assertIn('drawdown_pct', drawdown.columns)
        self.assertEqual(len(drawdown), len(self.equity_data))
    
    def test_calculate_metrics(self):
        """测试计算指标"""
        metrics = self.analyzer.calculate_metrics()
        
        self.assertIsInstance(metrics, dict)
        self.assertIn('total_return', metrics)
        self.assertIn('annual_return', metrics)
        self.assertIn('sharpe_ratio', metrics)
        self.assertIn('max_drawdown', metrics)
        self.assertIn('win_rate', metrics)
    
    def test_plot_equity_curve(self):
        """测试绘制权益曲线"""
        with tempfile.TemporaryDirectory() as tmpdir:
            fig_path = os.path.join(tmpdir, 'equity_curve.png')
            self.analyzer.plot_equity_curve(save_path=fig_path)
            self.assertTrue(os.path.exists(fig_path))
    
    def test_generate_report(self):
        """测试生成报告"""
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = os.path.join(tmpdir, 'report')
            self.analyzer.generate_report(output_dir=report_path)
            
            # 验证报告文件
            self.assertTrue(os.path.exists(os.path.join(report_path, 'metrics.csv')))
            self.assertTrue(os.path.exists(os.path.join(report_path, 'equity_curve.png')))
            self.assertTrue(os.path.exists(os.path.join(report_path, 'drawdown.png')))


if __name__ == '__main__':
    unittest.main()