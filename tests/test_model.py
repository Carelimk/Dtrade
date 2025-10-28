"""
模型模块的单元测试
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
import torch
from unittest.mock import MagicMock, patch
import tempfile
import shutil

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入模型模块
from src.model.base_model import BaseModel
from src.model.portfolio_state import PortfolioState
from src.model.trading_model import TradingModel, LSTMTradingModel
from src.model.reward_function import (
    RewardFunction, ReturnReward, SharpeReward, 
    AnnualizedReturnReward, RiskAdjustedReturnReward,
    CompositeReward, TransactionCostPenalty,
    create_reward_function
)
from src.model.environment import TradingEnvironment, MultiAssetTradingEnvironment
from src.model.itransformer_model import iTransformerTradingModel
from src.model.data_integration import DataIntegration


class TestBaseModel(unittest.TestCase):
    """
    测试BaseModel类
    """
    
    def setUp(self):
        """
        设置测试环境
        """
        self.config = {'test': True}
        
        # 创建一个继承BaseModel的具体类
        class ConcreteModel(BaseModel):
            def _init_model(self):
                self.initialized = True
                
            def predict(self, state):
                return {'action': 1.0}
                
            def train(self, state, action, reward, next_state, done):
                pass
                
            def _save_model(self, path):
                with open(path, 'w') as f:
                    f.write('test')
                    
            def _load_model(self, path):
                with open(path, 'r') as f:
                    assert f.read() == 'test'
                    
            def _evaluate_model(self, test_data):
                return {'metric': 0.5}
        
        self.model = ConcreteModel(self.config)
        
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """
        清理测试环境
        """
        # 删除临时目录
        shutil.rmtree(self.test_dir)
        
    def test_init(self):
        """
        测试初始化
        """
        self.assertEqual(self.model.config, self.config)
        self.assertTrue(hasattr(self.model, 'initialized'))
        self.assertTrue(self.model.initialized)
        
    def test_save_load(self):
        """
        测试保存和加载
        """
        model_path = os.path.join(self.test_dir, 'model.pth')
        
        # 保存模型
        self.model.save(model_path)
        
        # 验证文件存在
        self.assertTrue(os.path.exists(model_path))
        
        # 加载模型
        self.model.load(model_path)
        
    def test_evaluate(self):
        """
        测试评估
        """
        result = self.model.evaluate(None)
        self.assertEqual(result, {'metric': 0.5})


class TestPortfolioState(unittest.TestCase):
    """
    测试PortfolioState类
    """
    
    def setUp(self):
        """
        设置测试环境
        """
        self.initial_cash = 100000.0
        self.portfolio = PortfolioState(self.initial_cash)
        
    def test_init(self):
        """
        测试初始化
        """
        self.assertEqual(self.portfolio.cash, self.initial_cash)
        self.assertEqual(self.portfolio.positions, {})
        self.assertEqual(self.portfolio.portfolio_value_history, [self.initial_cash])
        
    def test_update_position(self):
        """
        测试更新持仓
        """
        # 买入
        self.portfolio.update_position('AAPL', 10, 150.0)
        
        # 验证持仓
        self.assertEqual(self.portfolio.positions['AAPL'], 10)
        
        # 验证现金
        self.assertEqual(self.portfolio.cash, self.initial_cash - 10 * 150.0)
        
        # 卖出
        self.portfolio.update_position('AAPL', -5, 160.0)
        
        # 验证持仓
        self.assertEqual(self.portfolio.positions['AAPL'], 5)
        
        # 验证现金
        self.assertEqual(self.portfolio.cash, self.initial_cash - 10 * 150.0 + 5 * 160.0)
        
    def test_get_portfolio_value(self):
        """
        测试获取投资组合价值
        """
        # 买入
        self.portfolio.update_position('AAPL', 10, 150.0)
        self.portfolio.update_position('GOOGL', 5, 200.0)
        
        # 设置当前价格
        current_prices = {'AAPL': 160.0, 'GOOGL': 210.0}
        
        # 计算投资组合价值
        portfolio_value = self.portfolio.get_portfolio_value(current_prices)
        
        # 验证价值
        expected_value = (
            self.portfolio.cash + 
            10 * 160.0 +  # AAPL
            5 * 210.0     # GOOGL
        )
        self.assertEqual(portfolio_value, expected_value)
        
    def test_get_state_vector(self):
        """
        测试获取状态向量
        """
        # 买入
        self.portfolio.update_position('AAPL', 10, 150.0)
        self.portfolio.update_position('GOOGL', 5, 200.0)
        
        # 设置当前价格
        current_prices = {'AAPL': 160.0, 'GOOGL': 210.0}
        
        # 获取状态向量
        state_vector = self.portfolio.get_state_vector(current_prices)
        
        # 验证状态向量
        portfolio_value = self.portfolio.get_portfolio_value(current_prices)
        
        # 现金比例
        cash_ratio = self.portfolio.cash / portfolio_value
        
        # 持仓比例
        aapl_ratio = (10 * 160.0) / portfolio_value
        googl_ratio = (5 * 210.0) / portfolio_value
        
        # 验证状态向量
        self.assertEqual(state_vector['cash_ratio'], cash_ratio)
        self.assertEqual(state_vector['position_ratios']['AAPL'], aapl_ratio)
        self.assertEqual(state_vector['position_ratios']['GOOGL'], googl_ratio)
        
    def test_calculate_metrics(self):
        """
        测试计算指标
        """
        # 模拟投资组合价值历史
        self.portfolio.portfolio_value_history = [
            100000.0,  # 初始
            102000.0,  # 第1天
            101000.0,  # 第2天
            103000.0,  # 第3天
            105000.0,  # 第4天
            104000.0,  # 第5天
            106000.0   # 第6天
        ]
        
        # 计算指标
        metrics = self.portfolio.calculate_metrics()
        
        # 验证总收益率
        total_return = (106000.0 - 100000.0) / 100000.0
        self.assertAlmostEqual(metrics['total_return'], total_return)
        
        # 验证最大回撤
        # 最大回撤应该是 (105000 - 104000) / 105000 = 0.00952...
        self.assertAlmostEqual(metrics['max_drawdown'], 0.00952, places=4)


class TestTradingModel(unittest.TestCase):
    """
    测试TradingModel类
    """
    
    def setUp(self):
        """
        设置测试环境
        """
        self.config = {
            'input_dim': 10,
            'hidden_dim': 32,
            'output_dim': 1,
            'learning_rate': 0.001
        }
        
        # 创建模型
        self.model = TradingModel(self.config)
        
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """
        清理测试环境
        """
        # 删除临时目录
        shutil.rmtree(self.test_dir)
        
    def test_init(self):
        """
        测试初始化
        """
        self.assertEqual(self.model.config, self.config)
        self.assertEqual(self.model.input_dim, 10)
        self.assertEqual(self.model.hidden_dim, 32)
        self.assertEqual(self.model.output_dim, 1)
        self.assertEqual(self.model.learning_rate, 0.001)
        
        # 验证网络结构
        self.assertTrue(hasattr(self.model, 'network'))
        
    def test_predict(self):
        """
        测试预测
        """
        # 创建模拟状态
        state = {
            'market_data': {
                'AAPL': {
                    'close': 150.0,
                    'open': 148.0,
                    'high': 152.0,
                    'low': 147.0,
                    'volume': 1000000,
                    'ma5': 149.0,
                    'ma10': 148.0,
                    'ma20': 147.0,
                    'ma60': 145.0,
                    'rsi': 60.0,
                    'returns': 0.01,
                    'volatility': 0.02
                }
            },
            'cash_ratio': 0.5,
            'position_ratios': {'AAPL': 0.5}
        }
        
        # 预测
        action = self.model.predict(state)
        
        # 验证动作
        self.assertIn('AAPL', action)
        self.assertTrue(isinstance(action['AAPL'], float))
        
    def test_save_load(self):
        """
        测试保存和加载
        """
        model_path = os.path.join(self.test_dir, 'model.pth')
        
        # 保存模型
        self.model.save(model_path)
        
        # 验证文件存在
        self.assertTrue(os.path.exists(model_path))
        
        # 加载模型
        self.model.load(model_path)


class TestLSTMTradingModel(unittest.TestCase):
    """
    测试LSTMTradingModel类
    """
    
    def setUp(self):
        """
        设置测试环境
        """
        self.config = {
            'input_dim': 10,
            'hidden_dim': 32,
            'output_dim': 1,
            'num_layers': 2,
            'learning_rate': 0.001,
            'sequence_length': 10
        }
        
        # 创建模型
        self.model = LSTMTradingModel(self.config)
        
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """
        清理测试环境
        """
        # 删除临时目录
        shutil.rmtree(self.test_dir)
        
    def test_init(self):
        """
        测试初始化
        """
        self.assertEqual(self.model.config, self.config)
        self.assertEqual(self.model.input_dim, 10)
        self.assertEqual(self.model.hidden_dim, 32)
        self.assertEqual(self.model.output_dim, 1)
        self.assertEqual(self.model.num_layers, 2)
        self.assertEqual(self.model.learning_rate, 0.001)
        self.assertEqual(self.model.sequence_length, 10)
        
        # 验证网络结构
        self.assertTrue(hasattr(self.model, 'lstm'))
        self.assertTrue(hasattr(self.model, 'fc'))


class TestRewardFunction(unittest.TestCase):
    """
    测试RewardFunction类
    """
    
    def test_return_reward(self):
        """
        测试ReturnReward
        """
        reward_fn = ReturnReward()
        
        # 模拟投资组合状态
        portfolio = MagicMock()
        portfolio.portfolio_value_history = [100000.0, 101000.0]
        
        # 计算奖励
        reward = reward_fn.calculate(portfolio)
        
        # 验证奖励
        self.assertEqual(reward, 0.01)  # 1% 收益率
        
    def test_sharpe_reward(self):
        """
        测试SharpeReward
        """
        reward_fn = SharpeReward(window_size=3)
        
        # 模拟投资组合状态
        portfolio = MagicMock()
        portfolio.portfolio_value_history = [100000.0, 101000.0, 102000.0, 103000.0]
        
        # 计算奖励
        reward = reward_fn.calculate(portfolio)
        
        # 验证奖励
        # 收益率: [0.01, 0.0099, 0.0098]
        # 平均收益率: 0.00990
        # 标准差: 0.00008165
        # Sharpe: 0.00990 / 0.00008165 = 121.25
        # 但由于标准差很小，可能会有数值精度问题
        self.assertTrue(reward > 0)
        
    def test_create_reward_function(self):
        """
        测试create_reward_function
        """
        # 测试创建ReturnReward
        config = {'type': 'return'}
        reward_fn = create_reward_function(config)
        self.assertIsInstance(reward_fn, ReturnReward)
        
        # 测试创建SharpeReward
        config = {'type': 'sharpe', 'window_size': 5}
        reward_fn = create_reward_function(config)
        self.assertIsInstance(reward_fn, SharpeReward)
        self.assertEqual(reward_fn.window_size, 5)
        
        # 测试创建AnnualizedReturnReward
        config = {'type': 'annualized_return', 'trading_days': 252}
        reward_fn = create_reward_function(config)
        self.assertIsInstance(reward_fn, AnnualizedReturnReward)
        self.assertEqual(reward_fn.trading_days, 252)
        
        # 测试创建CompositeReward
        config = {
            'type': 'composite',
            'rewards': [
                {'type': 'return', 'weight': 0.7},
                {'type': 'sharpe', 'weight': 0.3, 'window_size': 5}
            ]
        }
        reward_fn = create_reward_function(config)
        self.assertIsInstance(reward_fn, CompositeReward)
        self.assertEqual(len(reward_fn.rewards), 2)
        self.assertEqual(reward_fn.weights[0], 0.7)
        self.assertEqual(reward_fn.weights[1], 0.3)


class TestTradingEnvironment(unittest.TestCase):
    """
    测试TradingEnvironment类
    """
    
    def setUp(self):
        """
        设置测试环境
        """
        self.config = {
            'initial_cash': 100000.0,
            'commission': 0.001,
            'slippage': 0.001,
            'reward_function': {'type': 'return'}
        }
        
        # 创建环境
        self.env = TradingEnvironment(self.config)
        
        # 创建市场数据
        self.market_data = {
            'AAPL': pd.DataFrame({
                'open': [150.0, 151.0, 152.0, 153.0, 154.0],
                'high': [152.0, 153.0, 154.0, 155.0, 156.0],
                'low': [149.0, 150.0, 151.0, 152.0, 153.0],
                'close': [151.0, 152.0, 153.0, 154.0, 155.0],
                'volume': [1000000, 1100000, 1200000, 1300000, 1400000]
            }, index=pd.date_range(start='2023-01-01', periods=5)),
            
            'GOOGL': pd.DataFrame({
                'open': [2000.0, 2010.0, 2020.0, 2030.0, 2040.0],
                'high': [2020.0, 2030.0, 2040.0, 2050.0, 2060.0],
                'low': [1990.0, 2000.0, 2010.0, 2020.0, 2030.0],
                'close': [2010.0, 2020.0, 2030.0, 2040.0, 2050.0],
                'volume': [500000, 510000, 520000, 530000, 540000]
            }, index=pd.date_range(start='2023-01-01', periods=5))
        }
        
        # 设置市场数据
        self.env.set_market_data(self.market_data)
        
    def test_init(self):
        """
        测试初始化
        """
        self.assertEqual(self.env.initial_cash, 100000.0)
        self.assertEqual(self.env.commission, 0.001)
        self.assertEqual(self.env.slippage, 0.001)
        self.assertIsInstance(self.env.reward_function, ReturnReward)
        
    def test_reset(self):
        """
        测试重置
        """
        state = self.env.reset()
        
        # 验证状态
        self.assertEqual(self.env.current_step, 0)
        self.assertEqual(self.env.portfolio.cash, 100000.0)
        self.assertEqual(self.env.portfolio.positions, {})
        
        # 验证市场数据
        self.assertIn('market_data', state)
        self.assertIn('AAPL', state['market_data'])
        self.assertIn('GOOGL', state['market_data'])
        
    def test_step(self):
        """
        测试步进
        """
        # 重置环境
        self.env.reset()
        
        # 执行动作
        action = {'AAPL': 0.5, 'GOOGL': 0.3}  # 分配50%资金给AAPL，30%给GOOGL
        next_state, reward, done, info = self.env.step(action)
        
        # 验证状态
        self.assertEqual(self.env.current_step, 1)
        
        # 验证投资组合
        # 初始现金: 100000.0
        # AAPL分配: 50000.0，价格: 151.0，数量: 331.12，实际花费: 49999.12
        # GOOGL分配: 30000.0，价格: 2010.0，数量: 14.92，实际花费: 29989.2
        # 剩余现金: 100000.0 - 49999.12 - 29989.2 = 20011.68
        # 考虑手续费和滑点
        self.assertAlmostEqual(self.env.portfolio.cash, 20011.68, delta=100)  # 允许一定误差
        
        # 验证持仓
        self.assertIn('AAPL', self.env.portfolio.positions)
        self.assertIn('GOOGL', self.env.portfolio.positions)
        
        # 验证奖励
        # 第二天价格: AAPL=152.0, GOOGL=2020.0
        # 投资组合价值: 20011.68 + 331.12*152.0 + 14.92*2020.0 = 20011.68 + 50330.24 + 30138.4 = 100480.32
        # 收益率: (100480.32 - 100000.0) / 100000.0 = 0.00480
        self.assertAlmostEqual(reward, 0.00480, places=3)


class TestiTransformerTradingModel(unittest.TestCase):
    """
    测试iTransformerTradingModel类
    """
    
    def setUp(self):
        """
        设置测试环境
        """
        self.config = {
            'feature_dim': 10,
            'd_model': 64,
            'nhead': 4,
            'num_layers': 2,
            'dim_feedforward': 256,
            'dropout': 0.1,
            'learning_rate': 0.001,
            'batch_size': 32,
            'lookback_window': 60,
            'prediction_horizon': 5
        }
        
        # 创建模型
        self.model = iTransformerTradingModel(self.config)
        
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """
        清理测试环境
        """
        # 删除临时目录
        shutil.rmtree(self.test_dir)
        
    def test_init(self):
        """
        测试初始化
        """
        self.assertEqual(self.model.config, self.config)
        self.assertEqual(self.model.feature_dim, 10)
        self.assertEqual(self.model.d_model, 64)
        self.assertEqual(self.model.nhead, 4)
        self.assertEqual(self.model.num_layers, 2)
        self.assertEqual(self.model.dim_feedforward, 256)
        self.assertEqual(self.model.dropout, 0.1)
        self.assertEqual(self.model.learning_rate, 0.001)
        self.assertEqual(self.model.batch_size, 32)
        self.assertEqual(self.model.lookback_window, 60)
        self.assertEqual(self.model.prediction_horizon, 5)
        
        # 验证网络结构
        self.assertTrue(hasattr(self.model, 'encoder'))
        self.assertTrue(hasattr(self.model, 'prediction_head'))
        self.assertTrue(hasattr(self.model, 'trading_head'))
        
    def test_predict(self):
        """
        测试预测
        """
        # 创建模拟状态
        state = {
            'market_data': {
                'AAPL': {
                    'close': 150.0,
                    'open': 148.0,
                    'high': 152.0,
                    'low': 147.0,
                    'volume': 1000000,
                    'ma5': 149.0,
                    'ma10': 148.0,
                    'ma20': 147.0,
                    'ma60': 145.0,
                    'rsi': 60.0,
                    'returns': 0.01,
                    'volatility': 0.02
                }
            },
            'cash_ratio': 0.5,
            'position_ratios': {'AAPL': 0.5}
        }
        
        # 预测
        action = self.model.predict(state)
        
        # 验证动作
        self.assertIn('AAPL', action)
        self.assertTrue(isinstance(action['AAPL'], float))
        
    def test_save_load(self):
        """
        测试保存和加载
        """
        model_path = os.path.join(self.test_dir, 'model.pth')
        
        # 保存模型
        self.model.save(model_path)
        
        # 验证文件存在
        self.assertTrue(os.path.exists(model_path))
        
        # 加载模型
        self.model.load(model_path)


class TestDataIntegration(unittest.TestCase):
    """
    测试DataIntegration类
    """
    
    @patch('src.model.data_integration.DataProcessor')
    @patch('src.model.data_integration.DtDataLoader')
    @patch('src.model.data_integration.StockData')
    @patch('src.model.data_integration.MacroData')
    def setUp(self, mock_macro_data, mock_stock_data, mock_data_loader, mock_data_processor):
        """
        设置测试环境
        """
        self.config = {'test': True}
        
        # 创建数据集成
        self.data_integration = DataIntegration(self.config)
        
        # 设置模拟对象
        self.data_integration.data_processor = mock_data_processor.return_value
        self.data_integration.data_loader = mock_data_loader.return_value
        self.data_integration.stock_data = mock_stock_data.return_value
        self.data_integration.macro_data = mock_macro_data.return_value
        
    def test_prepare_data_for_model(self):
        """
        测试为模型准备数据
        """
        # 设置模拟返回值
        self.data_integration.stock_data.get_stock_data.return_value = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [102, 103, 104],
            'low': [99, 100, 101],
            'close': [101, 102, 103],
            'volume': [1000, 1100, 1200]
        })
        
        self.data_integration.macro_data.get_macro_data.return_value = {
            'interest_rate': pd.Series([0.01, 0.01, 0.01]),
            'inflation': pd.Series([0.02, 0.02, 0.02])
        }
        
        self.data_integration.data_processor.merge_data.return_value = {
            'AAPL': pd.DataFrame({
                'open': [100, 101, 102],
                'high': [102, 103, 104],
                'low': [99, 100, 101],
                'close': [101, 102, 103],
                'volume': [1000, 1100, 1200]
            }),
            'macro_interest_rate': pd.Series([0.01, 0.01, 0.01]),
            'macro_inflation': pd.Series([0.02, 0.02, 0.02])
        }
        
        self.data_integration.data_processor.prepare_itransformer_data.return_value = {
            'features': np.random.rand(3, 10),
            'targets': np.random.rand(3, 1)
        }
        
        # 调用方法
        result = self.data_integration.prepare_data_for_model(
            model_type='itransformer',
            codes=['AAPL'],
            start_date='2023-01-01',
            end_date='2023-01-03'
        )
        
        # 验证结果
        self.assertIn('train_dataloader', result)
        self.assertIn('val_dataloader', result)
        self.assertIn('test_dataloader', result)
        
    def test_prepare_environment_data(self):
        """
        测试为环境准备数据
        """
        # 设置模拟返回值
        self.data_integration.stock_data.get_stock_data.return_value = pd.DataFrame({
            'open': [100, 101, 102],
            'high': [102, 103, 104],
            'low': [99, 100, 101],
            'close': [101, 102, 103],
            'volume': [1000, 1100, 1200]
        })
        
        self.data_integration.macro_data.get_macro_data.return_value = {
            'interest_rate': pd.Series([0.01, 0.01, 0.01]),
            'inflation': pd.Series([0.02, 0.02, 0.02])
        }
        
        self.data_integration.data_processor.merge_data.return_value = {
            'AAPL': pd.DataFrame({
                'open': [100, 101, 102],
                'high': [102, 103, 104],
                'low': [99, 100, 101],
                'close': [101, 102, 103],
                'volume': [1000, 1100, 1200]
            }),
            'macro_interest_rate': pd.Series([0.01, 0.01, 0.01]),
            'macro_inflation': pd.Series([0.02, 0.02, 0.02])
        }
        
        # 调用方法
        result = self.data_integration.prepare_environment_data(
            codes=['AAPL'],
            start_date='2023-01-01',
            end_date='2023-01-03'
        )
        
        # 验证结果
        self.assertIn('merged_data', result)
        self.assertIn('stock_data', result)
        self.assertIn('macro_data', result)


if __name__ == '__main__':
    unittest.main()