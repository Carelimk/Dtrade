"""
QMT系统连接器
提供与券商QMT交易系统的接口
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple, Any, Callable
import json
import time
import threading
from datetime import datetime, timedelta
from enum import Enum
import os
import sys
from pathlib import Path

from .order import Order, OrderType, OrderStatus, OrderDirection, create_market_order, create_limit_order, create_stop_order

# 配置日志
logger = logging.getLogger(__name__)


class QMTConnectionStatus(Enum):
    """QMT连接状态"""
    DISCONNECTED = 0
    CONNECTING = 1
    CONNECTED = 2
    ERROR = 3


class QMTConnector:
    """
    QMT系统连接器
    提供与券商QMT交易系统的接口
    """
    
    def __init__(
        self,
        qmt_path: str,
        account_id: str,
        account_type: str = "STOCK",
        mode: str = "LIVE",
        callback_host: str = "localhost",
        callback_port: int = 9000
    ):
        """
        初始化QMT连接器
        
        Args:
            qmt_path: QMT安装路径
            account_id: 账户ID
            account_type: 账户类型，可选值：STOCK（股票）, FUTURE（期货）
            mode: 交易模式，可选值：LIVE（实盘）, SIMULATE（模拟）
            callback_host: 回调服务器主机名
            callback_port: 回调服务器端口
        """
        self.qmt_path = qmt_path
        self.account_id = account_id
        self.account_type = account_type
        self.mode = mode
        self.callback_host = callback_host
        self.callback_port = callback_port
        
        # 连接状态
        self._connection_status = QMTConnectionStatus.DISCONNECTED
        
        # QMT API对象
        self._qmt_api = None
        
        # 订单映射表，用于跟踪订单状态
        self._order_map = {}
        
        # 回调处理器
        self._callbacks = {
            "on_connected": [],
            "on_disconnected": [],
            "on_error": [],
            "on_order_status": [],
            "on_trade": [],
            "on_position": [],
            "on_account": [],
            "on_market_data": []
        }
        
        # 初始化锁，用于线程安全
        self._lock = threading.Lock()
        
        # 初始化QMT API
        self._init_qmt_api()
    
    def _init_qmt_api(self) -> None:
        """
        初始化QMT API
        """
        try:
            # 添加QMT路径到系统路径
            qmt_path = Path(self.qmt_path)
            if not qmt_path.exists():
                logger.error(f"QMT路径不存在: {self.qmt_path}")
                self._connection_status = QMTConnectionStatus.ERROR
                return
            
            # 添加QMT API路径到系统路径
            api_path = qmt_path / "python"
            if api_path.exists():
                sys.path.append(str(api_path))
            else:
                logger.error(f"QMT API路径不存在: {api_path}")
                self._connection_status = QMTConnectionStatus.ERROR
                return
            
            # 导入QMT API
            try:
                import qmt.api as qmt_api
                self._qmt_api = qmt_api
                logger.info("QMT API导入成功")
            except ImportError as e:
                logger.error(f"导入QMT API失败: {e}")
                self._connection_status = QMTConnectionStatus.ERROR
                return
            
            logger.info("QMT API初始化成功")
        except Exception as e:
            logger.error(f"初始化QMT API失败: {e}")
            self._connection_status = QMTConnectionStatus.ERROR
    
    def connect(self) -> bool:
        """
        连接到QMT系统
        
        Returns:
            bool: 连接是否成功
        """
        if self._connection_status == QMTConnectionStatus.CONNECTED:
            logger.info("已经连接到QMT系统")
            return True
        
        if self._qmt_api is None:
            logger.error("QMT API未初始化")
            return False
        
        try:
            logger.info("正在连接到QMT系统...")
            self._connection_status = QMTConnectionStatus.CONNECTING
            
            # 设置回调函数
            self._setup_callbacks()
            
            # 连接到QMT系统
            if self.mode == "LIVE":
                self._qmt_api.connect_real(
                    account_id=self.account_id,
                    account_type=self.account_type,
                    callback_host=self.callback_host,
                    callback_port=self.callback_port
                )
            else:  # SIMULATE
                self._qmt_api.connect_simulate(
                    account_id=self.account_id,
                    account_type=self.account_type,
                    callback_host=self.callback_host,
                    callback_port=self.callback_port
                )
            
            # 等待连接成功
            timeout = 10  # 10秒超时
            start_time = time.time()
            while self._connection_status == QMTConnectionStatus.CONNECTING:
                if time.time() - start_time > timeout:
                    logger.error("连接QMT系统超时")
                    self._connection_status = QMTConnectionStatus.ERROR
                    return False
                time.sleep(0.1)
            
            if self._connection_status == QMTConnectionStatus.CONNECTED:
                logger.info("连接QMT系统成功")
                return True
            else:
                logger.error("连接QMT系统失败")
                return False
        except Exception as e:
            logger.error(f"连接QMT系统异常: {e}")
            self._connection_status = QMTConnectionStatus.ERROR
            return False
    
    def disconnect(self) -> bool:
        """
        断开与QMT系统的连接
        
        Returns:
            bool: 断开连接是否成功
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.info("未连接到QMT系统")
            return True
        
        try:
            logger.info("正在断开与QMT系统的连接...")
            
            # 断开与QMT系统的连接
            self._qmt_api.disconnect()
            
            # 等待断开连接成功
            timeout = 5  # 5秒超时
            start_time = time.time()
            while self._connection_status == QMTConnectionStatus.CONNECTED:
                if time.time() - start_time > timeout:
                    logger.error("断开与QMT系统的连接超时")
                    return False
                time.sleep(0.1)
            
            logger.info("断开与QMT系统的连接成功")
            return True
        except Exception as e:
            logger.error(f"断开与QMT系统的连接异常: {e}")
            return False
    
    def _setup_callbacks(self) -> None:
        """
        设置QMT回调函数
        """
        if self._qmt_api is None:
            logger.error("QMT API未初始化")
            return
        
        # 连接回调
        self._qmt_api.set_on_connected_callback(self._on_connected)
        
        # 断开连接回调
        self._qmt_api.set_on_disconnected_callback(self._on_disconnected)
        
        # 错误回调
        self._qmt_api.set_on_error_callback(self._on_error)
        
        # 订单状态回调
        self._qmt_api.set_on_order_status_callback(self._on_order_status)
        
        # 成交回调
        self._qmt_api.set_on_trade_callback(self._on_trade)
        
        # 持仓回调
        self._qmt_api.set_on_position_callback(self._on_position)
        
        # 账户回调
        self._qmt_api.set_on_account_callback(self._on_account)
        
        # 行情数据回调
        self._qmt_api.set_on_market_data_callback(self._on_market_data)
    
    def _on_connected(self) -> None:
        """
        连接成功回调
        """
        logger.info("连接QMT系统成功")
        self._connection_status = QMTConnectionStatus.CONNECTED
        
        # 触发回调
        for callback in self._callbacks["on_connected"]:
            try:
                callback()
            except Exception as e:
                logger.error(f"执行on_connected回调异常: {e}")
    
    def _on_disconnected(self) -> None:
        """
        断开连接回调
        """
        logger.info("断开与QMT系统的连接")
        self._connection_status = QMTConnectionStatus.DISCONNECTED
        
        # 触发回调
        for callback in self._callbacks["on_disconnected"]:
            try:
                callback()
            except Exception as e:
                logger.error(f"执行on_disconnected回调异常: {e}")
    
    def _on_error(self, error_code: int, error_msg: str) -> None:
        """
        错误回调
        
        Args:
            error_code: 错误代码
            error_msg: 错误信息
        """
        logger.error(f"QMT系统错误: [{error_code}] {error_msg}")
        
        # 触发回调
        for callback in self._callbacks["on_error"]:
            try:
                callback(error_code, error_msg)
            except Exception as e:
                logger.error(f"执行on_error回调异常: {e}")
    
    def _on_order_status(self, order_data: Dict) -> None:
        """
        订单状态回调
        
        Args:
            order_data: 订单数据
        """
        logger.debug(f"收到订单状态更新: {order_data}")
        
        # 更新订单映射表
        order_id = order_data.get("order_id")
        if order_id and order_id in self._order_map:
            with self._lock:
                # 更新订单状态
                order = self._order_map[order_id]
                self._update_order_from_qmt(order, order_data)
        
        # 触发回调
        for callback in self._callbacks["on_order_status"]:
            try:
                callback(order_data)
            except Exception as e:
                logger.error(f"执行on_order_status回调异常: {e}")
    
    def _on_trade(self, trade_data: Dict) -> None:
        """
        成交回调
        
        Args:
            trade_data: 成交数据
        """
        logger.debug(f"收到成交信息: {trade_data}")
        
        # 更新订单映射表
        order_id = trade_data.get("order_id")
        if order_id and order_id in self._order_map:
            with self._lock:
                # 更新订单成交信息
                order = self._order_map[order_id]
                self._update_order_trade(order, trade_data)
        
        # 触发回调
        for callback in self._callbacks["on_trade"]:
            try:
                callback(trade_data)
            except Exception as e:
                logger.error(f"执行on_trade回调异常: {e}")
    
    def _on_position(self, position_data: Dict) -> None:
        """
        持仓回调
        
        Args:
            position_data: 持仓数据
        """
        logger.debug(f"收到持仓信息: {position_data}")
        
        # 触发回调
        for callback in self._callbacks["on_position"]:
            try:
                callback(position_data)
            except Exception as e:
                logger.error(f"执行on_position回调异常: {e}")
    
    def _on_account(self, account_data: Dict) -> None:
        """
        账户回调
        
        Args:
            account_data: 账户数据
        """
        logger.debug(f"收到账户信息: {account_data}")
        
        # 触发回调
        for callback in self._callbacks["on_account"]:
            try:
                callback(account_data)
            except Exception as e:
                logger.error(f"执行on_account回调异常: {e}")
    
    def _on_market_data(self, market_data: Dict) -> None:
        """
        行情数据回调
        
        Args:
            market_data: 行情数据
        """
        logger.debug(f"收到行情数据: {market_data}")
        
        # 触发回调
        for callback in self._callbacks["on_market_data"]:
            try:
                callback(market_data)
            except Exception as e:
                logger.error(f"执行on_market_data回调异常: {e}")
    
    def register_callback(self, event_type: str, callback: Callable) -> bool:
        """
        注册回调函数
        
        Args:
            event_type: 事件类型，可选值：on_connected, on_disconnected, on_error, on_order_status, on_trade, on_position, on_account, on_market_data
            callback: 回调函数
            
        Returns:
            bool: 注册是否成功
        """
        if event_type not in self._callbacks:
            logger.error(f"未知的事件类型: {event_type}")
            return False
        
        with self._lock:
            self._callbacks[event_type].append(callback)
        
        logger.info(f"注册{event_type}回调函数成功")
        return True
    
    def unregister_callback(self, event_type: str, callback: Callable) -> bool:
        """
        取消注册回调函数
        
        Args:
            event_type: 事件类型
            callback: 回调函数
            
        Returns:
            bool: 取消注册是否成功
        """
        if event_type not in self._callbacks:
            logger.error(f"未知的事件类型: {event_type}")
            return False
        
        with self._lock:
            if callback in self._callbacks[event_type]:
                self._callbacks[event_type].remove(callback)
                logger.info(f"取消注册{event_type}回调函数成功")
                return True
            else:
                logger.warning(f"回调函数未注册: {event_type}")
                return False
    
    def submit_order(self, order: Order) -> str:
        """
        提交订单
        
        Args:
            order: 订单对象
            
        Returns:
            str: 订单ID，如果提交失败则返回空字符串
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到QMT系统，无法提交订单")
            return ""
        
        try:
            # 转换为QMT订单格式
            qmt_order = self._convert_to_qmt_order(order)
            
            # 提交订单
            order_id = self._qmt_api.submit_order(qmt_order)
            
            if order_id:
                # 更新订单ID
                order.order_id = order_id
                
                # 添加到订单映射表
                with self._lock:
                    self._order_map[order_id] = order
                
                logger.info(f"提交订单成功: {order_id}")
                return order_id
            else:
                logger.error("提交订单失败")
                return ""
        except Exception as e:
            logger.error(f"提交订单异常: {e}")
            return ""
    
    def cancel_order(self, order_id: str) -> bool:
        """
        取消订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            bool: 取消是否成功
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到QMT系统，无法取消订单")
            return False
        
        try:
            # 取消订单
            result = self._qmt_api.cancel_order(order_id)
            
            if result:
                logger.info(f"取消订单成功: {order_id}")
                return True
            else:
                logger.error(f"取消订单失败: {order_id}")
                return False
        except Exception as e:
            logger.error(f"取消订单异常: {e}")
            return False
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """
        获取订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            Optional[Order]: 订单对象，如果不存在则返回None
        """
        with self._lock:
            if order_id in self._order_map:
                return self._order_map[order_id]
            else:
                logger.warning(f"订单不存在: {order_id}")
                return None
    
    def get_orders(self) -> List[Order]:
        """
        获取所有订单
        
        Returns:
            List[Order]: 订单列表
        """
        with self._lock:
            return list(self._order_map.values())
    
    def get_positions(self) -> Dict:
        """
        获取持仓信息
        
        Returns:
            Dict: 持仓信息
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到QMT系统，无法获取持仓信息")
            return {}
        
        try:
            # 获取持仓信息
            positions = self._qmt_api.get_positions()
            
            # 转换为标准格式
            result = {}
            for position in positions:
                symbol = position.get("symbol", "")
                if symbol:
                    result[symbol] = {
                        "symbol": symbol,
                        "quantity": position.get("quantity", 0),
                        "avg_price": position.get("avg_price", 0.0),
                        "market_value": position.get("market_value", 0.0),
                        "unrealized_pnl": position.get("unrealized_pnl", 0.0),
                        "realized_pnl": position.get("realized_pnl", 0.0),
                        "side": position.get("side", "")
                    }
            
            return result
        except Exception as e:
            logger.error(f"获取持仓信息异常: {e}")
            return {}
    
    def get_account_info(self) -> Dict:
        """
        获取账户信息
        
        Returns:
            Dict: 账户信息
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到QMT系统，无法获取账户信息")
            return {}
        
        try:
            # 获取账户信息
            account_info = self._qmt_api.get_account_info()
            
            # 转换为标准格式
            result = {
                "account_id": account_info.get("account_id", ""),
                "account_type": account_info.get("account_type", ""),
                "balance": account_info.get("balance", 0.0),
                "available": account_info.get("available", 0.0),
                "market_value": account_info.get("market_value", 0.0),
                "total_asset": account_info.get("total_asset", 0.0),
                "unrealized_pnl": account_info.get("unrealized_pnl", 0.0),
                "realized_pnl": account_info.get("realized_pnl", 0.0)
            }
            
            return result
        except Exception as e:
            logger.error(f"获取账户信息异常: {e}")
            return {}
    
    def get_market_data(self, symbols: List[str], fields: Optional[List[str]] = None) -> Dict:
        """
        获取行情数据
        
        Args:
            symbols: 证券代码列表
            fields: 字段列表，可选值：last, bid, ask, bid_volume, ask_volume, volume, open, high, low, close, pre_close, upper_limit, lower_limit
            
        Returns:
            Dict: 行情数据
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到QMT系统，无法获取行情数据")
            return {}
        
        if not fields:
            fields = ["last", "bid", "ask", "volume", "open", "high", "low", "close"]
        
        try:
            # 获取行情数据
            market_data = self._qmt_api.get_market_data(symbols, fields)
            
            # 转换为标准格式
            result = {}
            for symbol, data in market_data.items():
                result[symbol] = {}
                for field in fields:
                    if field in data:
                        result[symbol][field] = data[field]
            
            return result
        except Exception as e:
            logger.error(f"获取行情数据异常: {e}")
            return {}
    
    def get_historical_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        period: str = "1d",
        fields: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        获取历史数据
        
        Args:
            symbol: 证券代码
            start_date: 开始日期，格式：YYYY-MM-DD
            end_date: 结束日期，格式：YYYY-MM-DD
            period: 周期，可选值：1m, 5m, 15m, 30m, 60m, 1d, 1w, 1M
            fields: 字段列表，可选值：open, high, low, close, volume, amount
            
        Returns:
            pd.DataFrame: 历史数据
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到QMT系统，无法获取历史数据")
            return pd.DataFrame()
        
        if not fields:
            fields = ["open", "high", "low", "close", "volume"]
        
        try:
            # 获取历史数据
            historical_data = self._qmt_api.get_historical_data(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                period=period,
                fields=fields
            )
            
            # 转换为DataFrame
            df = pd.DataFrame(historical_data)
            
            # 设置索引
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df.set_index("date", inplace=True)
            
            return df
        except Exception as e:
            logger.error(f"获取历史数据异常: {e}")
            return pd.DataFrame()
    
    def _convert_to_qmt_order(self, order: Order) -> Dict:
        """
        将订单对象转换为QMT订单格式
        
        Args:
            order: 订单对象
            
        Returns:
            Dict: QMT订单格式
        """
        # 订单类型映射
        order_type_map = {
            OrderType.MARKET: "MARKET",
            OrderType.LIMIT: "LIMIT",
            OrderType.STOP: "STOP",
            OrderType.STOP_LIMIT: "STOP_LIMIT"
        }
        
        # 订单方向映射
        order_direction_map = {
            OrderDirection.BUY: "BUY",
            OrderDirection.SELL: "SELL"
        }
        
        # 转换为QMT订单格式
        qmt_order = {
            "symbol": order.symbol,
            "quantity": order.quantity,
            "direction": order_direction_map.get(order.direction, "BUY"),
            "order_type": order_type_map.get(order.order_type, "LIMIT"),
            "price": order.price if order.price is not None else 0.0,
            "stop_price": order.stop_price if order.stop_price is not None else 0.0,
            "time_in_force": "DAY",  # 默认为当日有效
            "account_id": self.account_id
        }
        
        return qmt_order
    
    def _update_order_from_qmt(self, order: Order, order_data: Dict) -> None:
        """
        根据QMT订单数据更新订单对象
        
        Args:
            order: 订单对象
            order_data: QMT订单数据
        """
        # 订单状态映射
        status_map = {
            "PENDING": OrderStatus.PENDING,
            "SUBMITTED": OrderStatus.SUBMITTED,
            "ACCEPTED": OrderStatus.ACCEPTED,
            "PARTIALLY_FILLED": OrderStatus.PARTIALLY_FILLED,
            "FILLED": OrderStatus.FILLED,
            "CANCELED": OrderStatus.CANCELED,
            "REJECTED": OrderStatus.REJECTED,
            "EXPIRED": OrderStatus.EXPIRED
        }
        
        # 更新订单状态
        if "status" in order_data:
            qmt_status = order_data["status"]
            if qmt_status in status_map:
                order.status = status_map[qmt_status]
        
        # 更新成交数量
        if "filled_quantity" in order_data:
            order.filled_quantity = order_data["filled_quantity"]
        
        # 更新成交均价
        if "avg_price" in order_data:
            order.avg_price = order_data["avg_price"]
        
        # 更新拒绝原因
        if "reject_reason" in order_data:
            order.reject_reason = order_data["reject_reason"]
        
        # 更新最后更新时间
        order.last_updated = datetime.now()
    
    def _update_order_trade(self, order: Order, trade_data: Dict) -> None:
        """
        根据成交数据更新订单对象
        
        Args:
            order: 订单对象
            trade_data: 成交数据
        """
        # 更新成交数量
        if "quantity" in trade_data:
            trade_quantity = trade_data["quantity"]
            order.filled_quantity += trade_quantity
        
        # 更新成交均价
        if "price" in trade_data and "quantity" in trade_data:
            trade_price = trade_data["price"]
            trade_quantity = trade_data["quantity"]
            
            # 计算新的成交均价
            if order.filled_quantity > 0:
                order.avg_price = ((order.avg_price * (order.filled_quantity - trade_quantity)) + (trade_price * trade_quantity)) / order.filled_quantity
        
        # 更新订单状态
        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
        elif order.filled_quantity > 0:
            order.status = OrderStatus.PARTIALLY_FILLED
        
        # 更新最后更新时间
        order.last_updated = datetime.now()


class QMTSimulatedConnector(QMTConnector):
    """
    QMT模拟连接器
    用于在没有实际QMT系统的情况下进行测试
    """
    
    def __init__(
        self,
        account_id: str = "SIMULATED",
        initial_balance: float = 1000000.0,
        latency_ms: int = 100
    ):
        """
        初始化QMT模拟连接器
        
        Args:
            account_id: 账户ID
            initial_balance: 初始资金
            latency_ms: 模拟延迟（毫秒）
        """
        # 初始化回调处理器
        self._callbacks = {
            "on_connected": [],
            "on_disconnected": [],
            "on_error": [],
            "on_order_status": [],
            "on_trade": [],
            "on_position": [],
            "on_account": [],
            "on_market_data": []
        }
        
        # 初始化锁，用于线程安全
        self._lock = threading.Lock()
        
        # 连接状态
        self._connection_status = QMTConnectionStatus.DISCONNECTED
        
        # 账户信息
        self._account = {
            "account_id": account_id,
            "account_type": "STOCK",
            "balance": initial_balance,
            "available": initial_balance,
            "market_value": 0.0,
            "total_asset": initial_balance,
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0
        }
        
        # 持仓信息
        self._positions = {}
        
        # 订单映射表
        self._order_map = {}
        
        # 订单计数器
        self._order_counter = 0
        
        # 模拟延迟
        self.latency_ms = latency_ms
        
        # 模拟行情数据
        self._market_data = {}
        
        # 模拟历史数据
        self._historical_data = {}
        
        # 模拟线程
        self._simulation_thread = None
        self._simulation_running = False
    
    def connect(self) -> bool:
        """
        连接到模拟系统
        
        Returns:
            bool: 连接是否成功
        """
        if self._connection_status == QMTConnectionStatus.CONNECTED:
            logger.info("已经连接到模拟系统")
            return True
        
        try:
            logger.info("正在连接到模拟系统...")
            self._connection_status = QMTConnectionStatus.CONNECTING
            
            # 启动模拟线程
            self._simulation_running = True
            self._simulation_thread = threading.Thread(target=self._simulation_loop)
            self._simulation_thread.daemon = True
            self._simulation_thread.start()
            
            # 模拟连接延迟
            time.sleep(self.latency_ms / 1000.0)
            
            # 更新连接状态
            self._connection_status = QMTConnectionStatus.CONNECTED
            
            # 触发连接成功回调
            for callback in self._callbacks["on_connected"]:
                try:
                    callback()
                except Exception as e:
                    logger.error(f"执行on_connected回调异常: {e}")
            
            logger.info("连接模拟系统成功")
            return True
        except Exception as e:
            logger.error(f"连接模拟系统异常: {e}")
            self._connection_status = QMTConnectionStatus.ERROR
            return False
    
    def disconnect(self) -> bool:
        """
        断开与模拟系统的连接
        
        Returns:
            bool: 断开连接是否成功
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.info("未连接到模拟系统")
            return True
        
        try:
            logger.info("正在断开与模拟系统的连接...")
            
            # 停止模拟线程
            self._simulation_running = False
            if self._simulation_thread and self._simulation_thread.is_alive():
                self._simulation_thread.join(timeout=2.0)
            
            # 更新连接状态
            self._connection_status = QMTConnectionStatus.DISCONNECTED
            
            # 触发断开连接回调
            for callback in self._callbacks["on_disconnected"]:
                try:
                    callback()
                except Exception as e:
                    logger.error(f"执行on_disconnected回调异常: {e}")
            
            logger.info("断开与模拟系统的连接成功")
            return True
        except Exception as e:
            logger.error(f"断开与模拟系统的连接异常: {e}")
            return False
    
    def _simulation_loop(self) -> None:
        """
        模拟线程主循环
        """
        logger.info("模拟线程启动")
        
        while self._simulation_running:
            try:
                # 处理订单
                self._process_orders()
                
                # 更新行情数据
                self._update_market_data()
                
                # 更新账户信息
                self._update_account()
                
                # 模拟延迟
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"模拟线程异常: {e}")
        
        logger.info("模拟线程停止")
    
    def _process_orders(self) -> None:
        """
        处理订单
        """
        with self._lock:
            for order_id, order in list(self._order_map.items()):
                # 只处理未完成的订单
                if order.status in [OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED]:
                    # 获取行情数据
                    market_data = self._market_data.get(order.symbol, {})
                    last_price = market_data.get("last", 0.0)
                    
                    # 如果没有行情数据，跳过处理
                    if last_price <= 0.0:
                        continue
                    
                    # 处理市价单
                    if order.order_type == OrderType.MARKET:
                        # 模拟成交
                        self._fill_order(order, last_price, order.quantity - order.filled_quantity)
                    
                    # 处理限价单
                    elif order.order_type == OrderType.LIMIT:
                        if (order.direction == OrderDirection.BUY and last_price <= order.price) or \
                           (order.direction == OrderDirection.SELL and last_price >= order.price):
                            # 模拟成交
                            self._fill_order(order, order.price, order.quantity - order.filled_quantity)
                    
                    # 处理止损单
                    elif order.order_type == OrderType.STOP:
                        if (order.direction == OrderDirection.BUY and last_price >= order.stop_price) or \
                           (order.direction == OrderDirection.SELL and last_price <= order.stop_price):
                            # 模拟成交
                            self._fill_order(order, last_price, order.quantity - order.filled_quantity)
                    
                    # 处理止损限价单
                    elif order.order_type == OrderType.STOP_LIMIT:
                        if (order.direction == OrderDirection.BUY and last_price >= order.stop_price) or \
                           (order.direction == OrderDirection.SELL and last_price <= order.stop_price):
                            # 转换为限价单
                            order.order_type = OrderType.LIMIT
                            
                            # 如果限价条件满足，模拟成交
                            if (order.direction == OrderDirection.BUY and last_price <= order.price) or \
                               (order.direction == OrderDirection.SELL and last_price >= order.price):
                                self._fill_order(order, order.price, order.quantity - order.filled_quantity)
    
    def _fill_order(self, order: Order, price: float, quantity: float) -> None:
        """
        模拟成交
        
        Args:
            order: 订单对象
            price: 成交价格
            quantity: 成交数量
        """
        # 更新订单
        order.filled_quantity += quantity
        
        # 计算新的成交均价
        if order.filled_quantity > 0:
            order.avg_price = ((order.avg_price * (order.filled_quantity - quantity)) + (price * quantity)) / order.filled_quantity
        
        # 更新订单状态
        if order.filled_quantity >= order.quantity:
            order.status = OrderStatus.FILLED
        else:
            order.status = OrderStatus.PARTIALLY_FILLED
        
        # 更新最后更新时间
        order.last_updated = datetime.now()
        
        # 更新持仓
        self._update_position(order.symbol, order.direction, quantity, price)
        
        # 更新账户
        self._update_account_on_fill(order.symbol, order.direction, quantity, price)
        
        # 触发订单状态回调
        order_data = order.to_dict()
        for callback in self._callbacks["on_order_status"]:
            try:
                callback(order_data)
            except Exception as e:
                logger.error(f"执行on_order_status回调异常: {e}")
        
        # 触发成交回调
        trade_data = {
            "order_id": order.order_id,
            "symbol": order.symbol,
            "direction": order.direction.value,
            "quantity": quantity,
            "price": price,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        for callback in self._callbacks["on_trade"]:
            try:
                callback(trade_data)
            except Exception as e:
                logger.error(f"执行on_trade回调异常: {e}")
    
    def _update_position(self, symbol: str, direction: OrderDirection, quantity: float, price: float) -> None:
        """
        更新持仓
        
        Args:
            symbol: 证券代码
            direction: 交易方向
            quantity: 交易数量
            price: 交易价格
        """
        # 获取当前持仓
        position = self._positions.get(symbol, {
            "symbol": symbol,
            "quantity": 0,
            "avg_price": 0.0,
            "market_value": 0.0,
            "unrealized_pnl": 0.0,
            "realized_pnl": 0.0,
            "side": ""
        })
        
        # 更新持仓
        if direction == OrderDirection.BUY:
            # 买入
            if position["quantity"] >= 0:
                # 增加多头持仓
                new_quantity = position["quantity"] + quantity
                position["avg_price"] = ((position["avg_price"] * position["quantity"]) + (price * quantity)) / new_quantity
                position["quantity"] = new_quantity
                position["side"] = "LONG"
            else:
                # 减少空头持仓
                if abs(position["quantity"]) >= quantity:
                    # 实现盈亏
                    realized_pnl = (position["avg_price"] - price) * quantity
                    position["realized_pnl"] += realized_pnl
                    
                    # 更新持仓
                    position["quantity"] += quantity
                    
                    # 如果持仓变为0，重置均价
                    if position["quantity"] == 0:
                        position["avg_price"] = 0.0
                        position["side"] = ""
                else:
                    # 实现盈亏
                    realized_pnl = (position["avg_price"] - price) * abs(position["quantity"])
                    position["realized_pnl"] += realized_pnl
                    
                    # 转为多头持仓
                    new_quantity = quantity + position["quantity"]
                    position["avg_price"] = price
                    position["quantity"] = new_quantity
                    position["side"] = "LONG"
        else:
            # 卖出
            if position["quantity"] <= 0:
                # 增加空头持仓
                new_quantity = position["quantity"] - quantity
                position["avg_price"] = ((position["avg_price"] * abs(position["quantity"])) + (price * quantity)) / abs(new_quantity)
                position["quantity"] = new_quantity
                position["side"] = "SHORT"
            else:
                # 减少多头持仓
                if position["quantity"] >= quantity:
                    # 实现盈亏
                    realized_pnl = (price - position["avg_price"]) * quantity
                    position["realized_pnl"] += realized_pnl
                    
                    # 更新持仓
                    position["quantity"] -= quantity
                    
                    # 如果持仓变为0，重置均价
                    if position["quantity"] == 0:
                        position["avg_price"] = 0.0
                        position["side"] = ""
                else:
                    # 实现盈亏
                    realized_pnl = (price - position["avg_price"]) * position["quantity"]
                    position["realized_pnl"] += realized_pnl
                    
                    # 转为空头持仓
                    new_quantity = position["quantity"] - quantity
                    position["avg_price"] = price
                    position["quantity"] = new_quantity
                    position["side"] = "SHORT"
        
        # 更新市值和未实现盈亏
        last_price = self._market_data.get(symbol, {}).get("last", price)
        position["market_value"] = abs(position["quantity"]) * last_price
        
        if position["quantity"] > 0:
            position["unrealized_pnl"] = (last_price - position["avg_price"]) * position["quantity"]
        elif position["quantity"] < 0:
            position["unrealized_pnl"] = (position["avg_price"] - last_price) * abs(position["quantity"])
        else:
            position["unrealized_pnl"] = 0.0
        
        # 更新持仓
        self._positions[symbol] = position
        
        # 触发持仓回调
        for callback in self._callbacks["on_position"]:
            try:
                callback(position)
            except Exception as e:
                logger.error(f"执行on_position回调异常: {e}")
    
    def _update_account_on_fill(self, symbol: str, direction: OrderDirection, quantity: float, price: float) -> None:
        """
        成交后更新账户
        
        Args:
            symbol: 证券代码
            direction: 交易方向
            quantity: 交易数量
            price: 交易价格
        """
        # 计算交易金额
        trade_value = quantity * price
        
        # 更新账户资金
        if direction == OrderDirection.BUY:
            self._account["available"] -= trade_value
        else:
            self._account["available"] += trade_value
        
        # 更新账户信息
        self._update_account()
    
    def _update_account(self) -> None:
        """
        更新账户信息
        """
        # 计算持仓市值
        market_value = sum(position["market_value"] for position in self._positions.values())
        
        # 计算未实现盈亏
        unrealized_pnl = sum(position["unrealized_pnl"] for position in self._positions.values())
        
        # 计算已实现盈亏
        realized_pnl = sum(position["realized_pnl"] for position in self._positions.values())
        
        # 更新账户信息
        self._account["market_value"] = market_value
        self._account["unrealized_pnl"] = unrealized_pnl
        self._account["realized_pnl"] = realized_pnl
        self._account["total_asset"] = self._account["balance"] + market_value
        
        # 触发账户回调
        for callback in self._callbacks["on_account"]:
            try:
                callback(self._account)
            except Exception as e:
                logger.error(f"执行on_account回调异常: {e}")
    
    def _update_market_data(self) -> None:
        """
        更新行情数据
        """
        # 在实际应用中，这里应该从外部数据源获取行情数据
        # 这里只是简单模拟
        for symbol in self._market_data:
            # 获取当前价格
            last_price = self._market_data[symbol].get("last", 100.0)
            
            # 模拟价格波动
            price_change = last_price * (np.random.random() * 0.002 - 0.001)
            new_price = max(0.01, last_price + price_change)
            
            # 更新行情数据
            self._market_data[symbol]["last"] = new_price
            self._market_data[symbol]["bid"] = new_price * 0.999
            self._market_data[symbol]["ask"] = new_price * 1.001
            self._market_data[symbol]["volume"] = self._market_data[symbol].get("volume", 0) + np.random.randint(100, 1000)
            
            # 如果是新的交易日，更新开盘价、最高价、最低价
            if "open" not in self._market_data[symbol]:
                self._market_data[symbol]["open"] = new_price
            
            self._market_data[symbol]["high"] = max(self._market_data[symbol].get("high", new_price), new_price)
            self._market_data[symbol]["low"] = min(self._market_data[symbol].get("low", new_price), new_price)
            self._market_data[symbol]["close"] = new_price
        
        # 触发行情数据回调
        for symbol, data in self._market_data.items():
            for callback in self._callbacks["on_market_data"]:
                try:
                    callback({"symbol": symbol, **data})
                except Exception as e:
                    logger.error(f"执行on_market_data回调异常: {e}")
    
    def submit_order(self, order: Order) -> str:
        """
        提交订单
        
        Args:
            order: 订单对象
            
        Returns:
            str: 订单ID，如果提交失败则返回空字符串
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到模拟系统，无法提交订单")
            return ""
        
        try:
            # 生成订单ID
            self._order_counter += 1
            order_id = f"SIM{self._order_counter:06d}"
            
            # 更新订单ID
            order.order_id = order_id
            
            # 更新订单状态
            order.status = OrderStatus.SUBMITTED
            order.submit_time = datetime.now()
            order.last_updated = datetime.now()
            
            # 添加到订单映射表
            with self._lock:
                self._order_map[order_id] = order
            
            # 模拟延迟
            time.sleep(self.latency_ms / 1000.0)
            
            # 更新订单状态为已接受
            order.status = OrderStatus.ACCEPTED
            order.last_updated = datetime.now()
            
            # 触发订单状态回调
            order_data = order.to_dict()
            for callback in self._callbacks["on_order_status"]:
                try:
                    callback(order_data)
                except Exception as e:
                    logger.error(f"执行on_order_status回调异常: {e}")
            
            logger.info(f"提交订单成功: {order_id}")
            return order_id
        except Exception as e:
            logger.error(f"提交订单异常: {e}")
            return ""
    
    def cancel_order(self, order_id: str) -> bool:
        """
        取消订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            bool: 取消是否成功
        """
        if self._connection_status != QMTConnectionStatus.CONNECTED:
            logger.error("未连接到模拟系统，无法取消订单")
            return False
        
        try:
            # 获取订单
            with self._lock:
                if order_id not in self._order_map:
                    logger.warning(f"订单不存在: {order_id}")
                    return False
                
                order = self._order_map[order_id]
            
            # 检查订单状态
            if order.status in [OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.REJECTED, OrderStatus.EXPIRED]:
                logger.warning(f"订单状态不允许取消: {order_id}, 状态: {order.status}")
                return False
            
            # 模拟延迟
            time.sleep(self.latency_ms / 1000.0)
            
            # 更新订单状态
            order.status = OrderStatus.CANCELED
            order.last_updated = datetime.now()
            
            # 触发订单状态回调
            order_data = order.to_dict()
            for callback in self._callbacks["on_order_status"]:
                try:
                    callback(order_data)
                except Exception as e:
                    logger.error(f"执行on_order_status回调异常: {e}")
            
            logger.info(f"取消订单成功: {order_id}")
            return True
        except Exception as e:
            logger.error(f"取消订单异常: {e}")
            return False
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """
        获取订单
        
        Args:
            order_id: 订单ID
            
        Returns:
            Optional[Order]: 订单对象，如果不存在则返回None
        """
        with self._lock:
            if order_id in self._order_map:
                return self._order_map[order_id]
            else:
                logger.warning(f"订单不存在: {order_id}")
                return None
    
    def get_orders(self) -> List[Order]:
        """
        获取所有订单
        
        Returns:
            List[Order]: 订单列表
        """
        with self._lock:
            return list(self._order_map.values())
    
    def get_positions(self) -> Dict:
        """
        获取持仓信息
        
        Returns:
            Dict: 持仓信息
        """
        return self._positions
    
    def get_account_info(self) -> Dict:
        """
        获取账户信息
        
        Returns:
            Dict: 账户信息
        """
        return self._account
    
    def get_market_data(self, symbols: List[str], fields: Optional[List[str]] = None) -> Dict:
        """
        获取行情数据
        
        Args:
            symbols: 证券代码列表
            fields: 字段列表
            
        Returns:
            Dict: 行情数据
        """
        if not fields:
            fields = ["last", "bid", "ask", "volume", "open", "high", "low", "close"]
        
        result = {}
        for symbol in symbols:
            # 如果没有该证券的行情数据，创建初始数据
            if symbol not in self._market_data:
                self._market_data[symbol] = {
                    "last": 100.0,
                    "bid": 99.9,
                    "ask": 100.1,
                    "volume": 0,
                    "open": 100.0,
                    "high": 100.0,
                    "low": 100.0,
                    "close": 100.0
                }
            
            # 获取行情数据
            data = self._market_data[symbol]
            
            # 过滤字段
            result[symbol] = {field: data.get(field, 0.0) for field in fields if field in data}
        
        return result
    
    def get_historical_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        period: str = "1d",
        fields: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        获取历史数据
        
        Args:
            symbol: 证券代码
            start_date: 开始日期
            end_date: 结束日期
            period: 周期
            fields: 字段列表
            
        Returns:
            pd.DataFrame: 历史数据
        """
        if not fields:
            fields = ["open", "high", "low", "close", "volume"]
        
        # 如果没有该证券的历史数据，创建模拟数据
        if symbol not in self._historical_data:
            # 解析日期
            start = datetime.strptime(start_date, "%Y-%m-%d")
            end = datetime.strptime(end_date, "%Y-%m-%d")
            
            # 生成日期序列
            if period == "1d":
                dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]
            elif period == "1m":
                # 生成分钟级别的日期序列
                dates = []
                current = start
                while current <= end:
                    if 9 <= current.hour < 15:  # 交易时段
                        dates.append(current)
                    current += timedelta(minutes=1)
            else:
                # 默认使用日级别
                dates = [start + timedelta(days=i) for i in range((end - start).days + 1)]
            
            # 生成模拟数据
            data = []
            price = 100.0
            for date in dates:
                # 模拟价格波动
                price_change = price * (np.random.random() * 0.02 - 0.01)
                price += price_change
                
                # 生成OHLC数据
                open_price = price * (1 + np.random.random() * 0.01 - 0.005)
                high_price = max(open_price, price) * (1 + np.random.random() * 0.01)
                low_price = min(open_price, price) * (1 - np.random.random() * 0.01)
                close_price = price
                volume = np.random.randint(10000, 100000)
                
                # 添加数据
                data.append({
                    "date": date,
                    "open": open_price,
                    "high": high_price,
                    "low": low_price,
                    "close": close_price,
                    "volume": volume
                })
            
            # 创建DataFrame
            self._historical_data[symbol] = pd.DataFrame(data)
        
        # 获取历史数据
        df = self._historical_data[symbol].copy()
        
        # 过滤日期
        df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
        
        # 过滤字段
        df = df[["date"] + [field for field in fields if field in df.columns]]
        
        # 设置索引
        df.set_index("date", inplace=True)
        
        return df