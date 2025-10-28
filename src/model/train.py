"""
模型训练流程
"""

import os
import json
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Tuple, Any, Union, Optional
from datetime import datetime
import matplotlib.pyplot as plt
from tqdm import tqdm

from .base_model import BaseModel
from .trading_model import TradingModel, LSTMTradingModel
from .environment import TradingEnvironment, MultiAssetTradingEnvironment
from .portfolio_state import PortfolioState
from .reward_function import create_reward_function

# 尝试导入数据获取模块
try:
    from ..data_acquisition.stock_fetcher import StockDataFetcher
    from ..data_acquisition.macro_fetcher import MacroDataFetcher
    from ..data_acquisition.data_processor import DataProcessor
    from ..data_acquisition.data_loader import DataLoader
    DATA_MODULE_AVAILABLE = True
except ImportError:
    DATA_MODULE_AVAILABLE = False


class ModelTrainer:
    """
    模型训练器，负责训练和评估模型
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化模型训练器
        
        Args:
            config: 训练配置
        """
        self.config = config
        
        # 创建模型
        model_config = config.get('model_config', {})
        model_type = model_config.get('type', 'trading_model')
        
        if model_type == 'lstm_trading_model':
            self.model = LSTMTradingModel(model_config)
        else:
            self.model = TradingModel(model_config)
        
        # 创建环境
        env_config = config.get('env_config', {})
        env_type = env_config.get('type', 'trading_environment')
        
        if env_type == 'multi_asset_trading_environment':
            self.env = MultiAssetTradingEnvironment(env_config)
        else:
            self.env = TradingEnvironment(env_config)
        
        # 训练参数
        self.epochs = config.get('epochs', 100)
        self.batch_size = config.get('batch_size', 32)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.early_stopping = config.get('early_stopping', True)
        self.patience = config.get('patience', 10)
        self.validation_split = config.get('validation_split', 0.2)
        
        # 数据参数
        self.data_config = config.get('data_config', {})
        self.train_start_date = self.data_config.get('train_start_date', '2010-01-01')
        self.train_end_date = self.data_config.get('train_end_date', '2019-12-31')
        self.test_start_date = self.data_config.get('test_start_date', '2020-01-01')
        self.test_end_date = self.data_config.get('test_end_date', '2021-12-31')
        
        # 保存路径
        self.save_dir = config.get('save_dir', './models')
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 日志
        self.log_dir = config.get('log_dir', './logs')
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 训练历史
        self.history = {
            'train_rewards': [],
            'val_rewards': [],
            'train_returns': [],
            'val_returns': [],
            'train_sharpe': [],
            'val_sharpe': []
        }
    
    def prepare_data(self) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        准备训练和测试数据
        
        Returns:
            训练数据和测试数据
        """
        if not DATA_MODULE_AVAILABLE:
            raise ImportError("数据获取模块不可用，请确保已正确安装")
        
        # 获取股票数据
        stock_codes = self.data_config.get('stock_codes', [])
        if not stock_codes:
            raise ValueError("未指定股票代码")
        
        # 创建数据获取器
        stock_fetcher = StockDataFetcher(self.data_config.get('stock_config', {}))
        
        # 获取宏观数据
        macro_indicators = self.data_config.get('macro_indicators', [])
        macro_fetcher = None
        if macro_indicators:
            macro_fetcher = MacroDataFetcher(self.data_config.get('macro_config', {}))
        
        # 创建数据处理器
        data_processor = DataProcessor(self.data_config.get('processor_config', {}))
        
        # 获取股票数据
        train_start = pd.to_datetime(self.train_start_date)
        train_end = pd.to_datetime(self.train_end_date)
        test_start = pd.to_datetime(self.test_start_date)
        test_end = pd.to_datetime(self.test_end_date)
        
        # 获取足够长的历史数据以计算技术指标
        lookback_days = self.data_config.get('lookback_days', 60)
        lookback_start = (train_start - pd.Timedelta(days=lookback_days)).strftime('%Y-%m-%d')
        
        # 获取股票数据
        stock_data = {}
        for code in stock_codes:
            try:
                # 训练数据
                train_data = stock_fetcher.fetch_stock_daily_data(
                    code, 
                    start_date=lookback_start, 
                    end_date=self.train_end_date
                )
                
                # 测试数据
                test_data = stock_fetcher.fetch_stock_daily_data(
                    code, 
                    start_date=lookback_start, 
                    end_date=self.test_end_date
                )
                
                # 处理数据
                train_data = data_processor.process_stock_data(train_data)
                test_data = data_processor.process_stock_data(test_data)
                
                # 添加到数据集
                stock_data[code] = {
                    'train': train_data[train_data.index >= train_start],
                    'test': test_data[test_data.index >= test_start]
                }
            except Exception as e:
                print(f"获取股票 {code} 数据失败: {e}")
        
        # 获取宏观数据
        macro_data = {}
        if macro_fetcher and macro_indicators:
            for indicator in macro_indicators:
                try:
                    # 训练数据
                    train_data = macro_fetcher.fetch_indicator_data(
                        indicator, 
                        start_date=lookback_start, 
                        end_date=self.train_end_date
                    )
                    
                    # 测试数据
                    test_data = macro_fetcher.fetch_indicator_data(
                        indicator, 
                        start_date=lookback_start, 
                        end_date=self.test_end_date
                    )
                    
                    # 处理数据
                    train_data = data_processor.process_macro_data(train_data)
                    test_data = data_processor.process_macro_data(test_data)
                    
                    # 添加到数据集
                    macro_data[indicator] = {
                        'train': train_data[train_data.index >= train_start],
                        'test': test_data[test_data.index >= test_start]
                    }
                except Exception as e:
                    print(f"获取宏观指标 {indicator} 数据失败: {e}")
        
        # 合并数据
        train_data = {}
        test_data = {}
        
        # 合并股票数据
        for code, data in stock_data.items():
            train_data[code] = data['train']
            test_data[code] = data['test']
        
        # 合并宏观数据（如果需要）
        if self.data_config.get('include_macro_in_market_data', False):
            for indicator, data in macro_data.items():
                train_data[f"macro_{indicator}"] = data['train']
                test_data[f"macro_{indicator}"] = data['test']
        
        return train_data, test_data
    
    def train(self, train_data: Dict[str, pd.DataFrame], val_data: Optional[Dict[str, pd.DataFrame]] = None) -> None:
        """
        训练模型
        
        Args:
            train_data: 训练数据
            val_data: 验证数据，如果为None则从训练数据中分割
        """
        # 设置环境数据
        self.env.set_market_data(train_data)
        
        # 如果没有验证数据，从训练数据中分割
        if val_data is None and self.validation_split > 0:
            # 按时间顺序分割
            dates = self.env.dates
            split_idx = int(len(dates) * (1 - self.validation_split))
            
            train_dates = dates[:split_idx]
            val_dates = dates[split_idx:]
            
            # 分割数据
            val_data = {}
            for code, data in train_data.items():
                val_data[code] = data[data.index.isin(val_dates)]
                train_data[code] = data[data.index.isin(train_dates)]
            
            # 更新环境数据
            self.env.set_market_data(train_data)
        
        # 创建验证环境
        val_env = None
        if val_data is not None:
            if isinstance(self.env, MultiAssetTradingEnvironment):
                val_env = MultiAssetTradingEnvironment(self.config.get('env_config', {}))
            else:
                val_env = TradingEnvironment(self.config.get('env_config', {}))
            val_env.set_market_data(val_data)
        
        # 训练循环
        best_val_reward = float('-inf')
        patience_counter = 0
        
        for epoch in range(self.epochs):
            print(f"Epoch {epoch+1}/{self.epochs}")
            
            # 重置环境
            state = self.env.reset()
            done = False
            episode_rewards = []
            
            # 训练一个完整的回测周期
            while not done:
                # 获取模型动作
                action = self.model.predict(state)
                
                # 执行动作
                next_state, reward, done, _ = self.env.step(action)
                
                # 收集训练数据
                self.model.train(state, action, reward, next_state, done)
                
                # 更新状态
                state = next_state
                episode_rewards.append(reward)
            
            # 计算训练指标
            train_performance = self.env.get_performance()
            train_reward = np.mean(episode_rewards) if episode_rewards else 0
            
            # 验证
            val_reward = 0
            val_performance = {'total_return': 0, 'sharpe_ratio': 0}
            
            if val_env is not None:
                val_reward, val_performance = self._validate(val_env)
            
            # 记录历史
            self.history['train_rewards'].append(train_reward)
            self.history['train_returns'].append(train_performance['total_return'])
            self.history['train_sharpe'].append(train_performance['sharpe_ratio'])
            
            if val_env is not None:
                self.history['val_rewards'].append(val_reward)
                self.history['val_returns'].append(val_performance['total_return'])
                self.history['val_sharpe'].append(val_performance['sharpe_ratio'])
            
            # 打印进度
            print(f"  Train - Reward: {train_reward:.4f}, Return: {train_performance['total_return']:.4f}, Sharpe: {train_performance['sharpe_ratio']:.4f}")
            if val_env is not None:
                print(f"  Val - Reward: {val_reward:.4f}, Return: {val_performance['total_return']:.4f}, Sharpe: {val_performance['sharpe_ratio']:.4f}")
            
            # 早停
            if self.early_stopping and val_env is not None:
                if val_reward > best_val_reward:
                    best_val_reward = val_reward
                    patience_counter = 0
                    
                    # 保存最佳模型
                    self._save_checkpoint(epoch, val_reward, val_performance)
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
        
        # 保存训练历史
        self._save_history()
    
    def _validate(self, val_env: TradingEnvironment) -> Tuple[float, Dict[str, float]]:
        """
        在验证环境中评估模型
        
        Args:
            val_env: 验证环境
            
        Returns:
            平均奖励和性能指标
        """
        # 重置环境
        state = val_env.reset()
        done = False
        episode_rewards = []
        
        # 运行一个完整的回测周期
        while not done:
            # 获取模型动作
            action = self.model.predict(state)
            
            # 执行动作
            next_state, reward, done, _ = val_env.step(action)
            
            # 收集奖励
            episode_rewards.append(reward)
            
            # 更新状态
            state = next_state
        
        # 计算验证指标
        val_performance = val_env.get_performance()
        val_reward = np.mean(episode_rewards) if episode_rewards else 0
        
        return val_reward, val_performance
    
    def test(self, test_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        测试模型
        
        Args:
            test_data: 测试数据
            
        Returns:
            测试结果
        """
        # 创建测试环境
        if isinstance(self.env, MultiAssetTradingEnvironment):
            test_env = MultiAssetTradingEnvironment(self.config.get('env_config', {}))
        else:
            test_env = TradingEnvironment(self.config.get('env_config', {}))
        
        # 设置测试数据
        test_env.set_market_data(test_data)
        
        # 重置环境
        state = test_env.reset()
        done = False
        
        # 记录测试过程
        states = []
        actions = []
        rewards = []
        portfolio_values = []
        dates = []
        
        # 运行一个完整的回测周期
        while not done:
            # 获取模型动作
            action = self.model.predict(state)
            
            # 执行动作
            next_state, reward, done, _ = test_env.step(action)
            
            # 记录数据
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            portfolio_values.append(next_state['portfolio_value'])
            dates.append(next_state['date'])
            
            # 更新状态
            state = next_state
        
        # 计算测试指标
        test_performance = test_env.get_performance()
        
        # 记录测试结果
        test_results = {
            'performance': test_performance,
            'portfolio_values': portfolio_values,
            'rewards': rewards,
            'dates': dates,
            'actions': actions
        }
        
        # 保存测试结果
        self._save_test_results(test_results)
        
        return test_results
    
    def _save_checkpoint(self, epoch: int, val_reward: float, val_performance: Dict[str, float]) -> None:
        """
        保存检查点
        
        Args:
            epoch: 当前轮次
            val_reward: 验证奖励
            val_performance: 验证性能
        """
        # 保存模型
        model_path = os.path.join(self.save_dir, f"model_epoch_{epoch+1}.pt")
        self.model.save(model_path)
        
        # 保存元数据
        metadata = {
            'epoch': epoch + 1,
            'val_reward': val_reward,
            'val_performance': val_performance,
            'config': self.config
        }
        
        metadata_path = os.path.join(self.save_dir, f"model_epoch_{epoch+1}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _save_history(self) -> None:
        """
        保存训练历史
        """
        # 保存历史数据
        history_path = os.path.join(self.log_dir, f"training_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        # 绘制训练曲线
        self._plot_training_curves()
    
    def _save_test_results(self, test_results: Dict[str, Any]) -> None:
        """
        保存测试结果
        
        Args:
            test_results: 测试结果
        """
        # 保存结果数据
        results_path = os.path.join(self.log_dir, f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        # 转换不可序列化的数据
        serializable_results = {
            'performance': test_results['performance'],
            'portfolio_values': test_results['portfolio_values'],
            'rewards': test_results['rewards'],
            'dates': [str(d) for d in test_results['dates']],
            'actions': [{k: float(v) for k, v in a.items()} for a in test_results['actions']]
        }
        
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        # 绘制测试曲线
        self._plot_test_curves(test_results)
    
    def _plot_training_curves(self) -> None:
        """
        绘制训练曲线
        """
        plt.figure(figsize=(15, 10))
        
        # 绘制奖励曲线
        plt.subplot(3, 1, 1)
        plt.plot(self.history['train_rewards'], label='Train')
        if self.history['val_rewards']:
            plt.plot(self.history['val_rewards'], label='Validation')
        plt.title('Rewards')
        plt.xlabel('Epoch')
        plt.ylabel('Reward')
        plt.legend()
        
        # 绘制收益率曲线
        plt.subplot(3, 1, 2)
        plt.plot(self.history['train_returns'], label='Train')
        if self.history['val_returns']:
            plt.plot(self.history['val_returns'], label='Validation')
        plt.title('Returns')
        plt.xlabel('Epoch')
        plt.ylabel('Return')
        plt.legend()
        
        # 绘制夏普比率曲线
        plt.subplot(3, 1, 3)
        plt.plot(self.history['train_sharpe'], label='Train')
        if self.history['val_sharpe']:
            plt.plot(self.history['val_sharpe'], label='Validation')
        plt.title('Sharpe Ratio')
        plt.xlabel('Epoch')
        plt.ylabel('Sharpe Ratio')
        plt.legend()
        
        plt.tight_layout()
        
        # 保存图像
        plt.savefig(os.path.join(self.log_dir, f"training_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"))
        plt.close()
    
    def _plot_test_curves(self, test_results: Dict[str, Any]) -> None:
        """
        绘制测试曲线
        
        Args:
            test_results: 测试结果
        """
        plt.figure(figsize=(15, 10))
        
        # 绘制投资组合价值曲线
        plt.subplot(2, 1, 1)
        plt.plot(test_results['dates'], test_results['portfolio_values'])
        plt.title('Portfolio Value')
        plt.xlabel('Date')
        plt.ylabel('Value')
        plt.xticks(rotation=45)
        
        # 绘制奖励曲线
        plt.subplot(2, 1, 2)
        plt.plot(test_results['dates'], test_results['rewards'])
        plt.title('Rewards')
        plt.xlabel('Date')
        plt.ylabel('Reward')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        # 保存图像
        plt.savefig(os.path.join(self.log_dir, f"test_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"))
        plt.close()


class iTransformerTrainer(ModelTrainer):
    """
    iTransformer模型训练器，专门用于训练iTransformer模型
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化iTransformer模型训练器
        
        Args:
            config: 训练配置
        """
        super().__init__(config)
        
        # 导入iTransformer模型
        try:
            from .itransformer_model import iTransformerTradingModel
            self.model = iTransformerTradingModel(config.get('model_config', {}))
        except ImportError:
            raise ImportError("iTransformer模型不可用，请确保已正确安装")
    
    def prepare_data(self) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        准备iTransformer模型的训练和测试数据
        
        Returns:
            训练数据和测试数据
        """
        if not DATA_MODULE_AVAILABLE:
            raise ImportError("数据获取模块不可用，请确保已正确安装")
        
        # 获取数据处理器
        data_processor = DataProcessor(self.data_config.get('processor_config', {}))
        
        # 调用基类方法获取原始数据
        train_data, test_data = super().prepare_data()
        
        # 为iTransformer模型准备特殊格式的数据
        train_data_itransformer = data_processor.prepare_itransformer_data(train_data)
        test_data_itransformer = data_processor.prepare_itransformer_data(test_data)
        
        return train_data_itransformer, test_data_itransformer
        
    def _train_epoch(self) -> Tuple[float, float]:
        """
        训练一个周期，针对iTransformer模型的特殊实现
        
        Returns:
            训练奖励和收益率
        """
        # 设置模型为训练模式
        self.model.set_train_mode(True)
        
        # 批量训练
        total_loss = 0.0
        batch_count = 0
        
        for batch in self.train_data:
            # 获取特征和标签
            features, targets = batch
            
            # 计算损失并更新模型
            loss = self.model.update(features, targets)
            
            total_loss += loss
            batch_count += 1
        
        # 计算平均损失
        avg_loss = total_loss / max(1, batch_count)
        
        # 使用环境评估模型性能
        return self._evaluate_in_environment('train')
    
    def _validate(self) -> Tuple[float, float]:
        """
        验证模型，针对iTransformer模型的特殊实现
        
        Returns:
            验证奖励和收益率
        """
        # 设置模型为评估模式
        self.model.set_train_mode(False)
        
        # 使用环境评估模型性能
        return self._evaluate_in_environment('validation')
    
    def _test(self) -> Tuple[float, float]:
        """
        测试模型，针对iTransformer模型的特殊实现
        
        Returns:
            测试奖励和收益率
        """
        # 设置模型为评估模式
        self.model.set_train_mode(False)
        
        # 使用环境评估模型性能
        return self._evaluate_in_environment('test')
    
    def _evaluate_in_environment(self, mode: str) -> Tuple[float, float]:
        """
        在交易环境中评估模型性能
        
        Args:
            mode: 评估模式，'train', 'validation' 或 'test'
            
        Returns:
            奖励和收益率
        """
        # 重置环境
        state = self.env.reset(mode=mode)
        
        done = False
        total_reward = 0.0
        
        # 评估循环
        while not done:
            # 预测动作
            action = self.model.predict(state)
            
            # 执行动作
            next_state, reward, done, info = self.env.step(action)
            
            # 更新状态
            state = next_state
            
            # 累积奖励
            total_reward += reward
        
        # 获取环境性能
        performance = self.env.get_performance()
        
        # 如果是测试模式，可视化结果
        if mode == 'test':
            self.env.render()
        
        return total_reward, performance.get('total_return', 0.0)


def train_model(config_path: str) -> None:
    """
    从配置文件训练模型
    
    Args:
        config_path: 配置文件路径
    """
    # 加载配置
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # 创建训练器
    if config.get('model_config', {}).get('type') == 'itransformer':
        trainer = iTransformerTrainer(config)
    else:
        trainer = ModelTrainer(config)
    
    # 准备数据
    train_data, test_data = trainer.prepare_data()
    
    # 训练模型
    trainer.train(train_data)
    
    # 测试模型
    test_results = trainer.test(test_data)
    
    # 打印测试结果
    print("测试结果:")
    print(f"  总收益率: {test_results['performance']['total_return']:.4f}")
    print(f"  年化收益率: {test_results['performance']['annual_return']:.4f}")
    print(f"  夏普比率: {test_results['performance']['sharpe_ratio']:.4f}")
    print(f"  最大回撤: {test_results['performance']['max_drawdown']:.4f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="训练交易模型")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    
    args = parser.parse_args()
    train_model(args.config)