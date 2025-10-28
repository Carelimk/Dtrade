"""
执行引擎模块
负责处理交易指令的执行，包括订单路由、执行和状态跟踪
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Callable, Any, Union
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from src.trading.order import Order, OrderStatus, OrderType, OrderDirection

# 配置日志
logger = logging.getLogger(__name__)


class ExecutionHandler(ABC):
    """
    执行处理器抽象基类
    定义执行引擎的接口
    """
    
    @abstractmethod
    def submit_order(self, order: Order) -> bool:
        """
        提交订单
        
        Args:
            order: 订单对象
            
        Returns:
            bool: 是否成功提交
        """
        pass
    
    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """
        取消订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            bool: 是否成功取消
        """
        pass
    
    @abstractmethod
    def get_order(self, order_id: str) -> Optional[Order]:
        """
        获取订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            Optional[Order]: 订单对象，如果不存在则返回None
        """
        pass
    
    @abstractmethod
    def get_open_orders(self) -> List[Order]:
        """
        获取所有未完成订单
        
        Returns:
            List[Order]: 未完成订单列表
        """
        pass


class ExecutionEngine:
    """
    执行引擎
    负责管理订单执行和状态跟踪
    """
    
    def __init__(self, execution_handler: ExecutionHandler):
        """
        初始化执行引擎
        
        Args:
            execution_handler: 执行处理器
        """
        self.execution_handler = execution_handler
        self.orders: Dict[str, Order] = {}  # 订单字典，key为订单ID
        self.callbacks: Dict[str, List[Callable[[Order], None]]] = {}  # 订单回调函数
        self._executor = ThreadPoolExecutor(max_workers=5)  # 线程池
        
    def submit_order(self, order: Order, callback: Optional[Callable[[Order], None]] = None) -> bool:
        """
        提交订单
        
        Args:
            order: 订单对象
            callback: 订单状态变化回调函数
            
        Returns:
            bool: 是否成功提交
        """
        # 记录订单
        self.orders[order.order_id] = order
        
        # 注册回调
        if callback:
            if order.order_id not in self.callbacks:
                self.callbacks[order.order_id] = []
            self.callbacks[order.order_id].append(callback)
        
        # 提交订单
        success = self.execution_handler.submit_order(order)
        
        if success:
            order.update(status=OrderStatus.SUBMITTED)
            logger.info(f"订单已提交: {order.order_id}, {order.symbol}, {order.direction.value}, {order.quantity}")
        else:
            order.update(status=OrderStatus.REJECTED)
            logger.error(f"订单提交失败: {order.order_id}")
            
        # 触发回调
        self._trigger_callbacks(order)
            
        return success
    
    def cancel_order(self, order_id: str) -> bool:
        """
        取消订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            bool: 是否成功取消
        """
        if order_id not in self.orders:
            logger.warning(f"订单不存在: {order_id}")
            return False
            
        order = self.orders[order_id]
        
        if not order.is_active:
            logger.warning(f"订单已完成，无法取消: {order_id}")
            return False
            
        success = self.execution_handler.cancel_order(order_id)
        
        if success:
            order.update(status=OrderStatus.CANCELED)
            logger.info(f"订单已取消: {order_id}")
        else:
            logger.error(f"订单取消失败: {order_id}")
            
        # 触发回调
        self._trigger_callbacks(order)
            
        return success
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """
        获取订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            Optional[Order]: 订单对象，如果不存在则返回None
        """
        if order_id not in self.orders:
            return None
            
        # 从执行处理器获取最新状态
        updated_order = self.execution_handler.get_order(order_id)
        
        if updated_order:
            # 更新本地订单
            self.orders[order_id] = updated_order
            
        return self.orders.get(order_id)
    
    def get_open_orders(self) -> List[Order]:
        """
        获取所有未完成订单
        
        Returns:
            List[Order]: 未完成订单列表
        """
        # 从执行处理器获取最新状态
        open_orders = self.execution_handler.get_open_orders()
        
        # 更新本地订单
        for order in open_orders:
            self.orders[order.order_id] = order
            
        # 返回所有活跃订单
        return [order for order in self.orders.values() if order.is_active]
    
    def update_order(self, order_id: str, **kwargs) -> bool:
        """
        更新订单状态
        
        Args:
            order_id: 订单ID
            **kwargs: 更新的字段
            
        Returns:
            bool: 是否成功更新
        """
        if order_id not in self.orders:
            logger.warning(f"订单不存在: {order_id}")
            return False
            
        order = self.orders[order_id]
        order.update(**kwargs)
        
        # 触发回调
        self._trigger_callbacks(order)
        
        return True
    
    def _trigger_callbacks(self, order: Order) -> None:
        """
        触发订单回调
        
        Args:
            order: 订单对象
        """
        if order.order_id in self.callbacks:
            for callback in self.callbacks[order.order_id]:
                self._executor.submit(callback, order)
    
    def start_order_status_polling(self, interval: float = 1.0) -> None:
        """
        启动订单状态轮询
        
        Args:
            interval: 轮询间隔（秒）
        """
        def _polling_task():
            while True:
                try:
                    # 获取所有活跃订单
                    active_orders = [order for order in self.orders.values() if order.is_active]
                    
                    for order in active_orders:
                        # 获取最新状态
                        updated_order = self.execution_handler.get_order(order.order_id)
                        
                        if updated_order and updated_order.status != order.status:
                            # 更新本地订单
                            self.orders[order.order_id] = updated_order
                            
                            # 触发回调
                            self._trigger_callbacks(updated_order)
                            
                    # 等待下一次轮询
                    time.sleep(interval)
                except Exception as e:
                    logger.error(f"订单状态轮询异常: {e}")
                    time.sleep(interval)
        
        # 在线程池中启动轮询任务
        self._executor.submit(_polling_task)
    
    def close(self) -> None:
        """
        关闭执行引擎
        """
        self._executor.shutdown(wait=False)


class SimulatedExecutionHandler(ExecutionHandler):
    """
    模拟执行处理器
    用于回测和模拟交易
    """
    
    def __init__(self, latency: float = 0.0, slippage: float = 0.0, fill_probability: float = 1.0):
        """
        初始化模拟执行处理器
        
        Args:
            latency: 模拟延迟（秒）
            slippage: 模拟滑点（百分比）
            fill_probability: 成交概率（0-1）
        """
        self.orders: Dict[str, Order] = {}
        self.latency = latency
        self.slippage = slippage
        self.fill_probability = fill_probability
        self.market_data: Dict[str, Dict[str, float]] = {}  # 市场数据，用于模拟成交
        
    def set_market_data(self, market_data: Dict[str, Dict[str, float]]) -> None:
        """
        设置市场数据
        
        Args:
            market_data: 市场数据，格式为 {symbol: {price_type: price}}
        """
        self.market_data = market_data
        
    def submit_order(self, order: Order) -> bool:
        """
        提交订单
        
        Args:
            order: 订单对象
            
        Returns:
            bool: 是否成功提交
        """
        # 模拟延迟
        if self.latency > 0:
            time.sleep(self.latency)
            
        # 记录订单
        self.orders[order.order_id] = order
        
        # 模拟市价单立即成交
        if order.order_type == OrderType.MARKET:
            self._simulate_fill(order)
            
        return True
    
    def cancel_order(self, order_id: str) -> bool:
        """
        取消订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            bool: 是否成功取消
        """
        if order_id not in self.orders:
            return False
            
        order = self.orders[order_id]
        
        if not order.is_active:
            return False
            
        # 模拟延迟
        if self.latency > 0:
            time.sleep(self.latency)
            
        order.update(status=OrderStatus.CANCELED)
        return True
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """
        获取订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            Optional[Order]: 订单对象，如果不存在则返回None
        """
        return self.orders.get(order_id)
    
    def get_open_orders(self) -> List[Order]:
        """
        获取所有未完成订单
        
        Returns:
            List[Order]: 未完成订单列表
        """
        return [order for order in self.orders.values() if order.is_active]
    
    def update_market_data(self, symbol: str, price_data: Dict[str, float]) -> None:
        """
        更新市场数据
        
        Args:
            symbol: 交易标的代码
            price_data: 价格数据，格式为 {price_type: price}
        """
        if symbol not in self.market_data:
            self.market_data[symbol] = {}
            
        self.market_data[symbol].update(price_data)
        
        # 检查是否有订单可以成交
        self._check_order_fills()
    
    def _check_order_fills(self) -> None:
        """
        检查是否有订单可以成交
        """
        for order in self.get_open_orders():
            if order.order_type == OrderType.LIMIT:
                self._check_limit_order_fill(order)
            elif order.order_type == OrderType.STOP:
                self._check_stop_order_fill(order)
            elif order.order_type == OrderType.STOP_LIMIT:
                self._check_stop_limit_order_fill(order)
    
    def _check_limit_order_fill(self, order: Order) -> None:
        """
        检查限价单是否可以成交
        
        Args:
            order: 限价单
        """
        if order.symbol not in self.market_data:
            return
            
        market_price = self._get_market_price(order.symbol, order.direction)
        
        if market_price is None:
            return
            
        # 买单：市场价格 <= 限价
        # 卖单：市场价格 >= 限价
        if ((order.direction == OrderDirection.BUY and market_price <= order.price) or
            (order.direction == OrderDirection.SELL and market_price >= order.price)):
            self._simulate_fill(order)
    
    def _check_stop_order_fill(self, order: Order) -> None:
        """
        检查止损单是否可以成交
        
        Args:
            order: 止损单
        """
        if order.symbol not in self.market_data:
            return
            
        market_price = self._get_market_price(order.symbol, order.direction)
        
        if market_price is None:
            return
            
        # 买单：市场价格 >= 止损价格
        # 卖单：市场价格 <= 止损价格
        if ((order.direction == OrderDirection.BUY and market_price >= order.stop_price) or
            (order.direction == OrderDirection.SELL and market_price <= order.stop_price)):
            # 转为市价单成交
            self._simulate_fill(order)
    
    def _check_stop_limit_order_fill(self, order: Order) -> None:
        """
        检查止损限价单是否可以成交
        
        Args:
            order: 止损限价单
        """
        if order.symbol not in self.market_data:
            return
            
        market_price = self._get_market_price(order.symbol, order.direction)
        
        if market_price is None:
            return
            
        # 买单：市场价格 >= 止损价格，然后检查限价条件
        # 卖单：市场价格 <= 止损价格，然后检查限价条件
        if ((order.direction == OrderDirection.BUY and market_price >= order.stop_price) or
            (order.direction == OrderDirection.SELL and market_price <= order.stop_price)):
            # 检查限价条件
            if ((order.direction == OrderDirection.BUY and market_price <= order.price) or
                (order.direction == OrderDirection.SELL and market_price >= order.price)):
                self._simulate_fill(order)
    
    def _get_market_price(self, symbol: str, direction: OrderDirection) -> Optional[float]:
        """
        获取市场价格
        
        Args:
            symbol: 交易标的代码
            direction: 交易方向
            
        Returns:
            Optional[float]: 市场价格，如果不存在则返回None
        """
        if symbol not in self.market_data:
            return None
            
        # 买单使用卖价（ask），卖单使用买价（bid）
        if direction == OrderDirection.BUY:
            if 'ask' in self.market_data[symbol]:
                return self.market_data[symbol]['ask']
            elif 'close' in self.market_data[symbol]:
                return self.market_data[symbol]['close']
        else:
            if 'bid' in self.market_data[symbol]:
                return self.market_data[symbol]['bid']
            elif 'close' in self.market_data[symbol]:
                return self.market_data[symbol]['close']
                
        return None
    
    def _simulate_fill(self, order: Order) -> None:
        """
        模拟订单成交
        
        Args:
            order: 订单对象
        """
        # 检查成交概率
        if self.fill_probability < 1.0 and self.fill_probability < random.random():
            return
            
        # 获取成交价格
        fill_price = self._get_fill_price(order)
        
        if fill_price is None:
            return
            
        # 更新订单状态
        order.update(
            status=OrderStatus.FILLED,
            filled_quantity=order.quantity,
            avg_fill_price=fill_price
        )
        
        logger.info(f"订单已成交: {order.order_id}, {order.symbol}, {order.direction.value}, "
                   f"{order.quantity} @ {fill_price}")
    
    def _get_fill_price(self, order: Order) -> Optional[float]:
        """
        获取成交价格
        
        Args:
            order: 订单对象
            
        Returns:
            Optional[float]: 成交价格，如果不能成交则返回None
        """
        if order.symbol not in self.market_data:
            return None
            
        # 获取基准价格
        if order.order_type == OrderType.MARKET:
            # 市价单使用当前市场价格
            base_price = self._get_market_price(order.symbol, order.direction)
        elif order.order_type == OrderType.LIMIT:
            # 限价单使用限价
            base_price = order.price
        elif order.order_type == OrderType.STOP or order.order_type == OrderType.STOP_LIMIT:
            # 止损单使用市场价格
            base_price = self._get_market_price(order.symbol, order.direction)
        else:
            base_price = None
            
        if base_price is None:
            return None
            
        # 应用滑点
        if self.slippage > 0:
            if order.direction == OrderDirection.BUY:
                # 买单价格上浮
                fill_price = base_price * (1 + self.slippage)
            else:
                # 卖单价格下浮
                fill_price = base_price * (1 - self.slippage)
        else:
            fill_price = base_price
            
        return fill_price


# 导入随机模块，用于模拟成交概率
import random