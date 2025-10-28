"""
模型与交易模块集成
提供模型预测结果与交易执行之间的桥接功能
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Any, Tuple
from datetime import datetime, timedelta
import os
import json

from src.model.base_model import BaseModel
from src.model.lstm_model import LSTMTradingModel
from src.model.itransformer_model import iTransformerTradingModel
from src.trading.order import Order, OrderType, OrderDirection, OrderStatus
from src.trading.execution import ExecutionEngine
from src.trading.backtest import BacktestEngine, StrategyBacktester
from src.trading.performance import PerformanceAnalyzer

# 配置日志
logger = logging.getLogger(__name__)


class ModelBasedStrategy:
    """
    基于模型的交易策略
    使用训练好的模型生成交易信号并转换为交易订单
    """
    
    def __init__(
        self,
        model: BaseModel,
        symbols: List[str],
        position_size: float = 0.1,  # 每个交易信号的仓位大小（占总资金的比例）
        stop_loss: float = 0.05,     # 止损比例
        take_profit: float = 0.1,    # 止盈比例
        max_positions: int = 5,      # 最大持仓数量
        lookback_window: int = 20,   # 模型输入的历史数据窗口大小
        rebalance_freq: str = 'D',   # 调仓频率：'D'表示每日，'W'表示每周
        **kwargs
    ):
        """
        初始化基于模型的交易策略
        
        Args:
            model: 训练好的交易模型
            symbols: 交易标的列表
            position_size: 每个交易信号的仓位大小（占总资金的比例）
            stop_loss: 止损比例
            take_profit: 止盈比例
            max_positions: 最大持仓数量
            lookback_window: 模型输入的历史数据窗口大小
            rebalance_freq: 调仓频率
            **kwargs: 其他参数
        """
        self.model = model
        self.symbols = symbols
        self.position_size = position_size
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.max_positions = max_positions
        self.lookback_window = lookback_window
        self.rebalance_freq = rebalance_freq
        
        # 记录上次调仓日期
        self.last_rebalance_date = None
        
        # 记录当前持仓的止损/止盈价格
        self.position_targets = {}  # {symbol: {'stop_loss': price, 'take_profit': price}}
        
        logger.info(f"初始化基于模型的交易策略，模型类型: {type(model).__name__}, 交易标的: {symbols}")
    
    def generate_orders(self, date: datetime, market_data: Dict[str, pd.DataFrame], portfolio: Dict) -> List[Order]:
        """
        生成交易订单
        
        Args:
            date: 当前日期
            market_data: 市场数据，格式为 {symbol: DataFrame}
            portfolio: 投资组合状态
            
        Returns:
            List[Order]: 订单列表
        """
        orders = []
        
        # 检查是否需要调仓
        if not self._should_rebalance(date):
            # 如果不需要调仓，只检查止损/止盈
            stop_orders = self._check_stop_orders(date, market_data, portfolio)
            return stop_orders
        
        # 记录调仓日期
        self.last_rebalance_date = date
        
        # 获取模型预测
        predictions = self._get_model_predictions(date, market_data, portfolio)
        
        # 根据预测生成交易信号
        signals = self._generate_signals(predictions)
        
        # 根据信号和当前持仓生成订单
        position_orders = self._generate_position_orders(date, signals, market_data, portfolio)
        orders.extend(position_orders)
        
        logger.info(f"日期: {date}, 生成订单数量: {len(orders)}")
        
        return orders
    
    def _should_rebalance(self, date: datetime) -> bool:
        """
        判断是否需要调仓
        
        Args:
            date: 当前日期
            
        Returns:
            bool: 是否需要调仓
        """
        if self.last_rebalance_date is None:
            return True
        
        if self.rebalance_freq == 'D':
            return True
        elif self.rebalance_freq == 'W':
            # 每周一调仓
            return date.weekday() == 0
        elif self.rebalance_freq == 'M':
            # 每月第一个交易日调仓
            return date.day <= 5 and self.last_rebalance_date.month != date.month
        
        return True
    
    def _get_model_predictions(self, date: datetime, market_data: Dict[str, pd.DataFrame], portfolio: Dict) -> Dict[str, float]:
        """
        获取模型预测
        
        Args:
            date: 当前日期
            market_data: 市场数据
            portfolio: 投资组合状态
            
        Returns:
            Dict[str, float]: 预测结果，格式为 {symbol: prediction}
        """
        predictions = {}
        
        for symbol in self.symbols:
            if symbol not in market_data:
                continue
                
            # 获取历史数据
            df = market_data[symbol]
            if len(df) < self.lookback_window:
                continue
                
            # 准备模型输入数据
            input_data = self._prepare_model_input(symbol, df, portfolio)
            
            # 获取模型预测
            try:
                prediction = self.model.predict(input_data)
                predictions[symbol] = prediction
            except Exception as e:
                logger.error(f"模型预测错误，标的: {symbol}, 错误: {str(e)}")
        
        return predictions
    
    def _prepare_model_input(self, symbol: str, df: pd.DataFrame, portfolio: Dict) -> Dict:
        """
        准备模型输入数据
        
        Args:
            symbol: 交易标的
            df: 历史数据
            portfolio: 投资组合状态
            
        Returns:
            Dict: 模型输入数据
        """
        # 获取最近的历史数据
        recent_data = df.iloc[-self.lookback_window:].copy()
        
        # 计算技术指标
        recent_data = self._calculate_technical_indicators(recent_data)
        
        # 获取持仓信息
        position_info = None
        if 'positions' in portfolio and symbol in portfolio['positions']:
            position_info = portfolio['positions'][symbol]
        
        # 构建模型输入
        input_data = {
            'market_data': recent_data,
            'symbol': symbol,
            'portfolio_state': {
                'cash': portfolio['cash'],
                'equity': portfolio['equity'],
                'position': position_info
            }
        }
        
        return input_data
    
    def _calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算技术指标
        
        Args:
            df: 历史数据
            
        Returns:
            pd.DataFrame: 添加了技术指标的数据
        """
        # 复制数据，避免修改原始数据
        df = df.copy()
        
        # 确保有必要的价格列
        if 'close' not in df.columns:
            return df
        
        # 计算移动平均线
        df['ma5'] = df['close'].rolling(window=5).mean()
        df['ma10'] = df['close'].rolling(window=10).mean()
        df['ma20'] = df['close'].rolling(window=20).mean()
        
        # 计算相对强弱指标 (RSI)
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # 计算MACD
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # 填充NaN值
        df.fillna(method='bfill', inplace=True)
        
        return df
    
    def _generate_signals(self, predictions: Dict[str, float]) -> Dict[str, int]:
        """
        根据预测生成交易信号
        
        Args:
            predictions: 预测结果
            
        Returns:
            Dict[str, int]: 交易信号，1表示买入，-1表示卖出，0表示持有
        """
        signals = {}
        
        for symbol, prediction in predictions.items():
            # 根据预测值生成信号
            if isinstance(prediction, (list, np.ndarray)) and len(prediction) > 0:
                # 如果预测结果是数组，取第一个元素
                prediction_value = prediction[0]
            else:
                prediction_value = prediction
                
            # 转换为信号
            if prediction_value > 0.6:  # 强烈看涨信号
                signals[symbol] = 1
            elif prediction_value < 0.4:  # 强烈看跌信号
                signals[symbol] = -1
            else:  # 中性信号
                signals[symbol] = 0
        
        return signals
    
    def _generate_position_orders(self, date: datetime, signals: Dict[str, int], market_data: Dict[str, pd.DataFrame], portfolio: Dict) -> List[Order]:
        """
        根据信号和当前持仓生成订单
        
        Args:
            date: 当前日期
            signals: 交易信号
            market_data: 市场数据
            portfolio: 投资组合状态
            
        Returns:
            List[Order]: 订单列表
        """
        orders = []
        current_positions = portfolio.get('positions', {})
        
        # 计算当前持仓数量
        current_position_count = len(current_positions)
        
        # 处理卖出信号（平仓）
        for symbol, position in list(current_positions.items()):
            if symbol in signals and signals[symbol] == -1:
                # 卖出信号，平仓
                sell_order = Order(
                    order_id=f"sell_{symbol}_{date.strftime('%Y%m%d')}",
                    symbol=symbol,
                    order_type=OrderType.MARKET,
                    direction=OrderDirection.SELL,
                    quantity=position['quantity'],
                    price=None,
                    create_time=date
                )
                orders.append(sell_order)
                
                # 从持仓目标中移除
                if symbol in self.position_targets:
                    del self.position_targets[symbol]
                
                # 更新当前持仓数量
                current_position_count -= 1
        
        # 处理买入信号（开仓）
        buy_candidates = [(symbol, signal) for symbol, signal in signals.items() 
                         if signal == 1 and symbol not in current_positions]
        
        # 按预测值排序，选择最强的信号
        buy_candidates.sort(key=lambda x: signals[x[0]], reverse=True)
        
        # 计算可用于新开仓的数量
        available_new_positions = self.max_positions - current_position_count
        
        for symbol, _ in buy_candidates[:available_new_positions]:
            # 获取当前价格
            if symbol not in market_data or market_data[symbol].empty:
                continue
                
            current_price = market_data[symbol].iloc[-1]['close']
            
            # 计算购买数量
            position_value = portfolio['equity'] * self.position_size
            quantity = int(position_value / current_price)
            
            if quantity <= 0:
                continue
                
            # 创建买入订单
            buy_order = Order(
                order_id=f"buy_{symbol}_{date.strftime('%Y%m%d')}",
                symbol=symbol,
                order_type=OrderType.MARKET,
                direction=OrderDirection.BUY,
                quantity=quantity,
                price=None,
                create_time=date
            )
            orders.append(buy_order)
            
            # 设置止损止盈价格
            self.position_targets[symbol] = {
                'stop_loss': current_price * (1 - self.stop_loss),
                'take_profit': current_price * (1 + self.take_profit)
            }
        
        return orders
    
    def _check_stop_orders(self, date: datetime, market_data: Dict[str, pd.DataFrame], portfolio: Dict) -> List[Order]:
        """
        检查止损/止盈订单
        
        Args:
            date: 当前日期
            market_data: 市场数据
            portfolio: 投资组合状态
            
        Returns:
            List[Order]: 止损/止盈订单列表
        """
        orders = []
        current_positions = portfolio.get('positions', {})
        
        for symbol, position in list(current_positions.items()):
            if symbol not in market_data or market_data[symbol].empty:
                continue
                
            current_price = market_data[symbol].iloc[-1]['close']
            
            # 检查是否有止损/止盈目标
            if symbol in self.position_targets:
                targets = self.position_targets[symbol]
                
                # 检查止损
                if current_price <= targets['stop_loss']:
                    # 创建止损卖出订单
                    stop_loss_order = Order(
                        order_id=f"stop_loss_{symbol}_{date.strftime('%Y%m%d')}",
                        symbol=symbol,
                        order_type=OrderType.MARKET,
                        direction=OrderDirection.SELL,
                        quantity=position['quantity'],
                        price=None,
                        create_time=date
                    )
                    orders.append(stop_loss_order)
                    
                    # 从持仓目标中移除
                    del self.position_targets[symbol]
                    
                    logger.info(f"触发止损，标的: {symbol}, 价格: {current_price}, 止损价: {targets['stop_loss']}")
                
                # 检查止盈
                elif current_price >= targets['take_profit']:
                    # 创建止盈卖出订单
                    take_profit_order = Order(
                        order_id=f"take_profit_{symbol}_{date.strftime('%Y%m%d')}",
                        symbol=symbol,
                        order_type=OrderType.MARKET,
                        direction=OrderDirection.SELL,
                        quantity=position['quantity'],
                        price=None,
                        create_time=date
                    )
                    orders.append(take_profit_order)
                    
                    # 从持仓目标中移除
                    del self.position_targets[symbol]
                    
                    logger.info(f"触发止盈，标的: {symbol}, 价格: {current_price}, 止盈价: {targets['take_profit']}")
        
        return orders


class ModelTradingIntegration:
    """
    模型与交易系统集成
    提供模型训练、回测和实盘交易的集成功能
    """
    
    def __init__(
        self,
        model_type: str = 'lstm',
        model_params: Dict = None,
        strategy_params: Dict = None,
        backtest_params: Dict = None,
        data_dir: str = './data',
        model_dir: str = './models',
        results_dir: str = './results'
    ):
        """
        初始化模型交易集成
        
        Args:
            model_type: 模型类型，支持 'lstm' 和 'itransformer'
            model_params: 模型参数
            strategy_params: 策略参数
            backtest_params: 回测参数
            data_dir: 数据目录
            model_dir: 模型目录
            results_dir: 结果目录
        """
        self.model_type = model_type
        self.model_params = model_params or {}
        self.strategy_params = strategy_params or {}
        self.backtest_params = backtest_params or {}
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.results_dir = results_dir
        
        # 创建目录
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        
        # 初始化模型
        self.model = self._create_model()
        
        logger.info(f"初始化模型交易集成，模型类型: {model_type}")
    
    def _create_model(self) -> BaseModel:
        """
        创建模型
        
        Returns:
            BaseModel: 创建的模型实例
        """
        if self.model_type.lower() == 'lstm':
            return LSTMTradingModel(**self.model_params)
        elif self.model_type.lower() == 'itransformer':
            return iTransformerTradingModel(**self.model_params)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
    
    def load_data(self, symbols: List[str], start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
        """
        加载数据
        
        Args:
            symbols: 交易标的列表
            start_date: 开始日期
            end_date: 结束日期
            
        Returns:
            Dict[str, pd.DataFrame]: 加载的数据
        """
        data = {}
        
        for symbol in symbols:
            # 构建数据文件路径
            file_path = os.path.join(self.data_dir, f"{symbol}.csv")
            
            if not os.path.exists(file_path):
                logger.warning(f"数据文件不存在: {file_path}")
                continue
            
            # 读取数据
            df = pd.read_csv(file_path)
            
            # 转换日期列
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)
            elif 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'])
                df.set_index('datetime', inplace=True)
            
            # 过滤日期范围
            if start_date:
                df = df[df.index >= pd.to_datetime(start_date)]
            if end_date:
                df = df[df.index <= pd.to_datetime(end_date)]
            
            # 排序
            df.sort_index(inplace=True)
            
            data[symbol] = df
        
        logger.info(f"加载数据，标的数量: {len(data)}, 日期范围: {start_date} 至 {end_date}")
        
        return data
    
    def train_model(self, data: Dict[str, pd.DataFrame], train_ratio: float = 0.7, **kwargs) -> Dict:
        """
        训练模型
        
        Args:
            data: 训练数据
            train_ratio: 训练集比例
            **kwargs: 其他训练参数
            
        Returns:
            Dict: 训练结果
        """
        # 准备训练数据
        train_data, val_data = self._split_train_val_data(data, train_ratio)
        
        # 训练模型
        train_result = self.model.train(train_data, val_data, **kwargs)
        
        # 保存模型
        model_path = os.path.join(self.model_dir, f"{self.model_type}_model.pkl")
        self.model.save(model_path)
        
        logger.info(f"模型训练完成，保存至: {model_path}")
        
        return train_result
    
    def _split_train_val_data(self, data: Dict[str, pd.DataFrame], train_ratio: float) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        拆分训练集和验证集
        
        Args:
            data: 数据
            train_ratio: 训练集比例
            
        Returns:
            Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]: 训练集和验证集
        """
        train_data = {}
        val_data = {}
        
        for symbol, df in data.items():
            # 计算拆分点
            split_idx = int(len(df) * train_ratio)
            
            # 拆分数据
            train_data[symbol] = df.iloc[:split_idx].copy()
            val_data[symbol] = df.iloc[split_idx:].copy()
        
        return train_data, val_data
    
    def backtest(self, data: Dict[str, pd.DataFrame], symbols: List[str], **kwargs) -> Dict:
        """
        回测
        
        Args:
            data: 回测数据
            symbols: 交易标的列表
            **kwargs: 其他回测参数
            
        Returns:
            Dict: 回测结果
        """
        # 更新回测参数
        backtest_params = self.backtest_params.copy()
        backtest_params.update(kwargs)
        
        # 创建回测引擎
        backtest_engine = BacktestEngine(
            data=data,
            **backtest_params
        )
        
        # 创建策略
        strategy_params = self.strategy_params.copy()
        strategy_params['symbols'] = symbols
        strategy = ModelBasedStrategy(
            model=self.model,
            **strategy_params
        )
        
        # 定义策略函数
        def strategy_func(date, market_data, portfolio):
            return strategy.generate_orders(date, market_data, portfolio)
        
        # 运行回测
        results = backtest_engine.run(strategy_func)
        
        # 保存回测结果
        result_path = os.path.join(self.results_dir, f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(result_path, exist_ok=True)
        
        # 保存回测配置
        config = {
            'model_type': self.model_type,
            'model_params': self.model_params,
            'strategy_params': self.strategy_params,
            'backtest_params': backtest_params,
            'symbols': symbols,
            'results': results
        }
        
        with open(os.path.join(result_path, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4, default=str)
        
        # 保存回测结果图表
        backtest_engine.save_results(result_path)
        
        logger.info(f"回测完成，结果保存至: {result_path}")
        
        return results, backtest_engine
    
    def evaluate_performance(self, backtest_engine: BacktestEngine, output_dir: str = None) -> Dict:
        """
        评估绩效
        
        Args:
            backtest_engine: 回测引擎
            output_dir: 输出目录
            
        Returns:
            Dict: 绩效评估结果
        """
        # 创建绩效分析器
        equity_data = pd.DataFrame({
            'equity': [state['equity'] for state in backtest_engine.equity_curve],
            'date': [state['date'] for state in backtest_engine.equity_curve]
        })
        equity_data.set_index('date', inplace=True)
        
        # 转换交易历史为DataFrame
        trades_df = pd.DataFrame(backtest_engine.trade_history)
        
        # 创建绩效分析器
        analyzer = PerformanceAnalyzer(equity_data, trades_df)
        
        # 计算绩效指标
        metrics = analyzer.calculate_metrics()
        
        # 生成绩效报告
        if output_dir:
            analyzer.generate_report(output_dir)
            logger.info(f"绩效报告已生成，保存至: {output_dir}")
        
        return metrics
    
    def load_model(self, model_path: str) -> None:
        """
        加载模型
        
        Args:
            model_path: 模型路径
        """
        self.model.load(model_path)
        logger.info(f"模型加载完成，路径: {model_path}")
    
    def run_live_trading(self, execution_engine: ExecutionEngine, data_loader: Callable, symbols: List[str], **kwargs) -> None:
        """
        运行实盘交易
        
        Args:
            execution_engine: 执行引擎
            data_loader: 数据加载函数
            symbols: 交易标的列表
            **kwargs: 其他参数
        """
        # 创建策略
        strategy_params = self.strategy_params.copy()
        strategy_params['symbols'] = symbols
        strategy = ModelBasedStrategy(
            model=self.model,
            **strategy_params
        )
        
        # 运行实盘交易逻辑
        logger.info("开始实盘交易")
        
        # 实盘交易逻辑在这里实现
        # 这里只是一个示例框架，实际实现需要根据具体的交易系统进行定制
        
        logger.info("实盘交易已启动")