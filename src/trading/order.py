"""
订单数据结构模块
定义交易系统中使用的各种订单类型和状态
"""

import uuid
from enum import Enum
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Dict, Any, Union


class OrderType(Enum):
    """订单类型枚举"""
    MARKET = "market"  # 市价单
    LIMIT = "limit"    # 限价单
    STOP = "stop"      # 止损单
    STOP_LIMIT = "stop_limit"  # 止损限价单
    TRAILING_STOP = "trailing_stop"  # 追踪止损单


class OrderStatus(Enum):
    """订单状态枚举"""
    PENDING = "pending"  # 等待中
    SUBMITTED = "submitted"  # 已提交
    PARTIAL = "partial"  # 部分成交
    FILLED = "filled"  # 全部成交
    CANCELED = "canceled"  # 已取消
    REJECTED = "rejected"  # 被拒绝
    EXPIRED = "expired"  # 已过期


class OrderDirection(Enum):
    """订单方向枚举"""
    BUY = "buy"  # 买入
    SELL = "sell"  # 卖出


@dataclass
class Order:
    """
    订单数据结构
    包含订单的所有必要信息
    """
    # 基本信息
    order_id: str  # 订单ID
    symbol: str  # 交易标的代码
    direction: OrderDirection  # 交易方向
    order_type: OrderType  # 订单类型
    quantity: float  # 数量
    price: Optional[float] = None  # 价格（市价单可为None）
    stop_price: Optional[float] = None  # 止损价格（仅止损单和止损限价单需要）
    
    # 状态信息
    status: OrderStatus = OrderStatus.PENDING  # 订单状态
    filled_quantity: float = 0.0  # 已成交数量
    avg_fill_price: Optional[float] = None  # 平均成交价格
    
    # 时间信息
    create_time: datetime = None  # 创建时间
    update_time: datetime = None  # 最后更新时间
    expire_time: Optional[datetime] = None  # 过期时间（可选）
    
    # 额外信息
    account_id: Optional[str] = None  # 账户ID
    client_order_id: Optional[str] = None  # 客户订单ID
    tags: Optional[Dict[str, Any]] = None  # 标签，用于存储额外信息
    
    def __post_init__(self):
        """初始化后处理"""
        if self.order_id is None:
            self.order_id = str(uuid.uuid4())
        
        if self.create_time is None:
            self.create_time = datetime.now()
            self.update_time = self.create_time
            
        if self.tags is None:
            self.tags = {}
    
    @property
    def remaining_quantity(self) -> float:
        """获取剩余未成交数量"""
        return self.quantity - self.filled_quantity
    
    @property
    def is_active(self) -> bool:
        """判断订单是否处于活跃状态"""
        active_statuses = [OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIAL]
        return self.status in active_statuses
    
    @property
    def is_done(self) -> bool:
        """判断订单是否已完成（成交、取消、拒绝或过期）"""
        return not self.is_active
    
    def update(self, 
               status: Optional[OrderStatus] = None,
               filled_quantity: Optional[float] = None,
               avg_fill_price: Optional[float] = None,
               **kwargs) -> None:
        """
        更新订单状态
        
        Args:
            status: 新的订单状态
            filled_quantity: 已成交数量
            avg_fill_price: 平均成交价格
            **kwargs: 其他需要更新的字段
        """
        if status is not None:
            self.status = status
            
        if filled_quantity is not None:
            self.filled_quantity = filled_quantity
            
        if avg_fill_price is not None:
            self.avg_fill_price = avg_fill_price
            
        # 更新其他字段
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
                
        # 更新时间
        self.update_time = datetime.now()
        
        # 如果全部成交，更新状态
        if self.filled_quantity >= self.quantity and self.status != OrderStatus.FILLED:
            self.status = OrderStatus.FILLED
    
    def cancel(self) -> bool:
        """
        取消订单
        
        Returns:
            bool: 是否成功取消
        """
        if not self.is_active:
            return False
            
        self.status = OrderStatus.CANCELED
        self.update_time = datetime.now()
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        """
        将订单转换为字典格式
        
        Returns:
            Dict[str, Any]: 订单字典
        """
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "direction": self.direction.value,
            "order_type": self.order_type.value,
            "quantity": self.quantity,
            "price": self.price,
            "stop_price": self.stop_price,
            "status": self.status.value,
            "filled_quantity": self.filled_quantity,
            "avg_fill_price": self.avg_fill_price,
            "create_time": self.create_time.isoformat() if self.create_time else None,
            "update_time": self.update_time.isoformat() if self.update_time else None,
            "expire_time": self.expire_time.isoformat() if self.expire_time else None,
            "account_id": self.account_id,
            "client_order_id": self.client_order_id,
            "tags": self.tags
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Order':
        """
        从字典创建订单
        
        Args:
            data: 订单字典
            
        Returns:
            Order: 订单对象
        """
        # 处理枚举类型
        direction = OrderDirection(data.pop("direction"))
        order_type = OrderType(data.pop("order_type"))
        status = OrderStatus(data.pop("status"))
        
        # 处理时间
        create_time = datetime.fromisoformat(data.pop("create_time")) if data.get("create_time") else None
        update_time = datetime.fromisoformat(data.pop("update_time")) if data.get("update_time") else None
        expire_time = datetime.fromisoformat(data.pop("expire_time")) if data.get("expire_time") else None
        
        # 创建订单
        order = cls(
            direction=direction,
            order_type=order_type,
            **data
        )
        
        # 设置状态和时间
        order.status = status
        order.create_time = create_time
        order.update_time = update_time
        order.expire_time = expire_time
        
        return order


def create_market_order(symbol: str, direction: OrderDirection, quantity: float, 
                       account_id: Optional[str] = None, **kwargs) -> Order:
    """
    创建市价单
    
    Args:
        symbol: 交易标的代码
        direction: 交易方向
        quantity: 数量
        account_id: 账户ID
        **kwargs: 其他参数
        
    Returns:
        Order: 市价单对象
    """
    return Order(
        order_id=kwargs.pop("order_id", None),
        symbol=symbol,
        direction=direction,
        order_type=OrderType.MARKET,
        quantity=quantity,
        price=None,
        account_id=account_id,
        **kwargs
    )


def create_limit_order(symbol: str, direction: OrderDirection, quantity: float, price: float,
                      account_id: Optional[str] = None, **kwargs) -> Order:
    """
    创建限价单
    
    Args:
        symbol: 交易标的代码
        direction: 交易方向
        quantity: 数量
        price: 价格
        account_id: 账户ID
        **kwargs: 其他参数
        
    Returns:
        Order: 限价单对象
    """
    return Order(
        order_id=kwargs.pop("order_id", None),
        symbol=symbol,
        direction=direction,
        order_type=OrderType.LIMIT,
        quantity=quantity,
        price=price,
        account_id=account_id,
        **kwargs
    )


def create_stop_order(symbol: str, direction: OrderDirection, quantity: float, stop_price: float,
                     account_id: Optional[str] = None, **kwargs) -> Order:
    """
    创建止损单
    
    Args:
        symbol: 交易标的代码
        direction: 交易方向
        quantity: 数量
        stop_price: 止损价格
        account_id: 账户ID
        **kwargs: 其他参数
        
    Returns:
        Order: 止损单对象
    """
    return Order(
        order_id=kwargs.pop("order_id", None),
        symbol=symbol,
        direction=direction,
        order_type=OrderType.STOP,
        quantity=quantity,
        stop_price=stop_price,
        account_id=account_id,
        **kwargs
    )