"""
绩效评估模块
负责计算和分析交易策略的绩效指标
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# 配置日志
logger = logging.getLogger(__name__)


class PerformanceAnalyzer:
    """
    绩效分析器
    计算和分析交易策略的绩效指标
    """
    
    def __init__(
        self,
        equity_df: pd.DataFrame,
        trades_df: Optional[pd.DataFrame] = None,
        benchmark_returns: Optional[pd.Series] = None,
        risk_free_rate: float = 0.0
    ):
        """
        初始化绩效分析器
        
        Args:
            equity_df: 权益曲线数据，包含日期索引和equity列
            trades_df: 交易记录数据，可选
            benchmark_returns: 基准收益率序列，可选
            risk_free_rate: 无风险利率，年化，默认为0
        """
        self.equity_df = equity_df
        self.trades_df = trades_df
        self.benchmark_returns = benchmark_returns
        self.risk_free_rate = risk_free_rate
        
        # 预处理数据
        self._preprocess_data()
    
    def _preprocess_data(self) -> None:
        """
        预处理数据
        - 计算每日收益率
        - 计算累计收益率
        - 计算回撤
        """
        # 确保索引是日期类型
        if not isinstance(self.equity_df.index, pd.DatetimeIndex):
            self.equity_df.index = pd.to_datetime(self.equity_df.index)
        
        # 计算每日收益率
        self.equity_df['daily_returns'] = self.equity_df['equity'].pct_change().fillna(0)
        
        # 计算累计收益率
        initial_equity = self.equity_df['equity'].iloc[0]
        self.equity_df['cumulative_returns'] = (self.equity_df['equity'] / initial_equity) - 1
        
        # 计算回撤
        self.equity_df['peak'] = self.equity_df['equity'].cummax()
        self.equity_df['drawdown'] = (self.equity_df['equity'] - self.equity_df['peak']) / self.equity_df['peak']
        
        # 如果有基准收益率，计算基准权益曲线
        if self.benchmark_returns is not None:
            # 确保基准收益率与权益曲线有相同的索引
            common_index = self.equity_df.index.intersection(self.benchmark_returns.index)
            if len(common_index) > 0:
                benchmark_returns = self.benchmark_returns.loc[common_index]
                
                # 计算基准权益曲线
                benchmark_equity = (1 + benchmark_returns).cumprod() * initial_equity
                self.equity_df['benchmark_equity'] = benchmark_equity
                
                # 计算基准回撤
                self.equity_df['benchmark_peak'] = self.equity_df['benchmark_equity'].cummax()
                self.equity_df['benchmark_drawdown'] = (self.equity_df['benchmark_equity'] - self.equity_df['benchmark_peak']) / self.equity_df['benchmark_peak']
                
                # 计算超额收益
                self.equity_df['excess_returns'] = self.equity_df['daily_returns'] - benchmark_returns
    
    def calculate_metrics(self) -> Dict:
        """
        计算绩效指标
        
        Returns:
            Dict: 绩效指标字典
        """
        metrics = {}
        
        # 基本指标
        metrics.update(self._calculate_basic_metrics())
        
        # 风险指标
        metrics.update(self._calculate_risk_metrics())
        
        # 交易指标
        if self.trades_df is not None and not self.trades_df.empty:
            metrics.update(self._calculate_trade_metrics())
        
        # 基准比较指标
        if 'benchmark_equity' in self.equity_df.columns:
            metrics.update(self._calculate_benchmark_metrics())
        
        return metrics
    
    def _calculate_basic_metrics(self) -> Dict:
        """
        计算基本绩效指标
        
        Returns:
            Dict: 基本绩效指标字典
        """
        metrics = {}
        
        # 总收益率
        metrics['total_return'] = self.equity_df['cumulative_returns'].iloc[-1]
        
        # 年化收益率
        days = (self.equity_df.index[-1] - self.equity_df.index[0]).days
        years = days / 365.0
        metrics['annual_return'] = (1 + metrics['total_return']) ** (1 / years) - 1 if years > 0 else 0
        
        # 每日收益率统计
        daily_returns = self.equity_df['daily_returns']
        metrics['daily_return_mean'] = daily_returns.mean()
        metrics['daily_return_std'] = daily_returns.std()
        metrics['daily_return_min'] = daily_returns.min()
        metrics['daily_return_max'] = daily_returns.max()
        
        # 正收益天数比例
        metrics['positive_days'] = (daily_returns > 0).sum() / len(daily_returns)
        
        # 最大单日收益和损失
        metrics['best_day'] = daily_returns.max()
        metrics['worst_day'] = daily_returns.min()
        
        return metrics
    
    def _calculate_risk_metrics(self) -> Dict:
        """
        计算风险指标
        
        Returns:
            Dict: 风险指标字典
        """
        metrics = {}
        
        daily_returns = self.equity_df['daily_returns']
        
        # 波动率（年化）
        metrics['volatility'] = daily_returns.std() * np.sqrt(252)
        
        # 最大回撤
        metrics['max_drawdown'] = self.equity_df['drawdown'].min()
        
        # 最大回撤持续时间
        drawdown_series = self.equity_df['drawdown']
        is_in_drawdown = drawdown_series < 0
        
        # 计算每次回撤的持续时间
        if is_in_drawdown.any():
            drawdown_periods = []
            current_period = 0
            
            for is_dd in is_in_drawdown:
                if is_dd:
                    current_period += 1
                else:
                    if current_period > 0:
                        drawdown_periods.append(current_period)
                        current_period = 0
            
            if current_period > 0:
                drawdown_periods.append(current_period)
                
            metrics['max_drawdown_duration'] = max(drawdown_periods) if drawdown_periods else 0
        else:
            metrics['max_drawdown_duration'] = 0
        
        # 夏普比率（年化）
        excess_return = daily_returns.mean() - (self.risk_free_rate / 252)
        metrics['sharpe_ratio'] = (excess_return / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0
        
        # 索提诺比率（年化）
        downside_deviation = daily_returns[daily_returns < 0].std()
        metrics['sortino_ratio'] = (excess_return / downside_deviation) * np.sqrt(252) if downside_deviation > 0 else 0
        
        # 卡尔玛比率
        metrics['calmar_ratio'] = metrics['annual_return'] / abs(metrics['max_drawdown']) if metrics['max_drawdown'] < 0 else 0
        
        return metrics
    
    def _calculate_trade_metrics(self) -> Dict:
        """
        计算交易指标
        
        Returns:
            Dict: 交易指标字典
        """
        metrics = {}
        
        trades_df = self.trades_df
        
        # 总交易次数
        metrics['total_trades'] = len(trades_df)
        
        # 计算每笔交易的盈亏
        if 'price' in trades_df.columns and 'quantity' in trades_df.columns and 'direction' in trades_df.columns:
            # 创建交易组合
            trades_df['value'] = trades_df['price'] * trades_df['quantity']
            trades_df['trade_value'] = np.where(trades_df['direction'] == 'BUY', -trades_df['value'], trades_df['value'])
            
            # 计算每个交易对的盈亏
            if 'symbol' in trades_df.columns:
                trades_by_symbol = trades_df.groupby('symbol')
                
                profit_trades = 0
                loss_trades = 0
                total_profit = 0
                total_loss = 0
                
                for symbol, group in trades_by_symbol:
                    # 计算累计持仓
                    group = group.sort_values('date')
                    group['position'] = np.where(group['direction'] == 'BUY', group['quantity'], -group['quantity']).cumsum()
                    
                    # 找出平仓交易
                    closes = group[group['position'] == 0]
                    
                    if not closes.empty:
                        # 计算每次平仓的盈亏
                        for idx, close in closes.iterrows():
                            # 找出这次平仓之前的所有交易
                            prev_trades = group.loc[:idx]
                            
                            # 计算盈亏
                            pnl = prev_trades['trade_value'].sum()
                            
                            if pnl > 0:
                                profit_trades += 1
                                total_profit += pnl
                            else:
                                loss_trades += 1
                                total_loss += abs(pnl)
                
                # 计算胜率
                metrics['win_rate'] = profit_trades / (profit_trades + loss_trades) if (profit_trades + loss_trades) > 0 else 0
                
                # 计算盈亏比
                metrics['profit_factor'] = total_profit / total_loss if total_loss > 0 else float('inf')
                
                # 平均盈利和亏损
                metrics['avg_profit'] = total_profit / profit_trades if profit_trades > 0 else 0
                metrics['avg_loss'] = total_loss / loss_trades if loss_trades > 0 else 0
                
                # 平均持仓时间
                if 'date' in trades_df.columns:
                    trades_df = trades_df.sort_values('date')
                    trades_df['next_date'] = trades_df['date'].shift(-1)
                    holding_periods = (trades_df['next_date'] - trades_df['date']).dt.total_seconds() / (60 * 60 * 24)  # 转换为天
                    metrics['avg_holding_period'] = holding_periods.mean()
        
        return metrics
    
    def _calculate_benchmark_metrics(self) -> Dict:
        """
        计算基准比较指标
        
        Returns:
            Dict: 基准比较指标字典
        """
        metrics = {}
        
        # 基准总收益率
        initial_benchmark = self.equity_df['benchmark_equity'].iloc[0]
        final_benchmark = self.equity_df['benchmark_equity'].iloc[-1]
        metrics['benchmark_total_return'] = (final_benchmark / initial_benchmark) - 1
        
        # 基准年化收益率
        days = (self.equity_df.index[-1] - self.equity_df.index[0]).days
        years = days / 365.0
        metrics['benchmark_annual_return'] = (1 + metrics['benchmark_total_return']) ** (1 / years) - 1 if years > 0 else 0
        
        # 基准最大回撤
        metrics['benchmark_max_drawdown'] = self.equity_df['benchmark_drawdown'].min()
        
        # 超额收益
        metrics['excess_return'] = metrics['total_return'] - metrics['benchmark_total_return']
        
        # 年化超额收益
        metrics['annual_excess_return'] = metrics['annual_return'] - metrics['benchmark_annual_return']
        
        # 信息比率
        if 'excess_returns' in self.equity_df.columns:
            tracking_error = self.equity_df['excess_returns'].std() * np.sqrt(252)
            metrics['information_ratio'] = metrics['annual_excess_return'] / tracking_error if tracking_error > 0 else 0
        
        # 贝塔系数
        if 'benchmark_returns' in locals() and len(self.benchmark_returns) > 0:
            # 计算策略收益率与基准收益率的协方差
            cov_matrix = np.cov(self.equity_df['daily_returns'], self.benchmark_returns)
            metrics['beta'] = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] > 0 else 0
            
            # 阿尔法（年化）
            metrics['alpha'] = metrics['annual_return'] - (self.risk_free_rate + metrics['beta'] * (metrics['benchmark_annual_return'] - self.risk_free_rate))
        
        return metrics
    
    def plot_equity_curve(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        绘制权益曲线
        
        Args:
            figsize: 图表大小
        """
        plt.figure(figsize=figsize)
        
        # 设置绘图风格
        sns.set(style="whitegrid")
        
        # 绘制权益曲线
        plt.plot(self.equity_df.index, self.equity_df['equity'], label='Strategy', color='blue')
        
        # 绘制基准（如果有）
        if 'benchmark_equity' in self.equity_df.columns:
            plt.plot(self.equity_df.index, self.equity_df['benchmark_equity'], label='Benchmark', color='gray', alpha=0.7)
        
        plt.title('Equity Curve')
        plt.xlabel('Date')
        plt.ylabel('Portfolio Value')
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    def plot_drawdown(self, figsize: Tuple[int, int] = (12, 4)) -> None:
        """
        绘制回撤曲线
        
        Args:
            figsize: 图表大小
        """
        plt.figure(figsize=figsize)
        
        # 设置绘图风格
        sns.set(style="whitegrid")
        
        # 绘制回撤曲线
        plt.plot(self.equity_df.index, self.equity_df['drawdown'] * 100, label='Strategy', color='red')
        
        # 绘制基准回撤（如果有）
        if 'benchmark_drawdown' in self.equity_df.columns:
            plt.plot(self.equity_df.index, self.equity_df['benchmark_drawdown'] * 100, label='Benchmark', color='gray', alpha=0.7)
        
        plt.title('Drawdown')
        plt.xlabel('Date')
        plt.ylabel('Drawdown (%)')
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    def plot_returns_distribution(self, figsize: Tuple[int, int] = (12, 6)) -> None:
        """
        绘制收益率分布
        
        Args:
            figsize: 图表大小
        """
        plt.figure(figsize=figsize)
        
        # 设置绘图风格
        sns.set(style="whitegrid")
        
        # 绘制收益率分布
        sns.histplot(self.equity_df['daily_returns'] * 100, kde=True, color='blue')
        
        plt.title('Daily Returns Distribution')
        plt.xlabel('Daily Return (%)')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.show()
    
    def plot_monthly_returns(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        绘制月度收益率热图
        
        Args:
            figsize: 图表大小
        """
        # 计算月度收益率
        monthly_returns = self.equity_df['daily_returns'].resample('M').apply(lambda x: (1 + x).prod() - 1)
        
        # 创建月度收益率矩阵
        monthly_returns_matrix = monthly_returns.groupby([monthly_returns.index.year, monthly_returns.index.month]).first().unstack()
        
        plt.figure(figsize=figsize)
        
        # 设置绘图风格
        sns.set(style="whitegrid")
        
        # 绘制月度收益率热图
        sns.heatmap(monthly_returns_matrix * 100, annot=True, fmt=".2f", cmap="RdYlGn", center=0, linewidths=1)
        
        plt.title('Monthly Returns (%)')
        plt.xlabel('Month')
        plt.ylabel('Year')
        plt.tight_layout()
        plt.show()
    
    def generate_report(self, output_path: Optional[str] = None) -> None:
        """
        生成绩效报告
        
        Args:
            output_path: 输出路径，如果为None则只显示不保存
        """
        # 计算绩效指标
        metrics = self.calculate_metrics()
        
        # 创建图表
        fig = plt.figure(figsize=(15, 20))
        
        # 设置绘图风格
        sns.set(style="whitegrid")
        
        # 1. 权益曲线
        ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2)
        self.equity_df['equity'].plot(ax=ax1, color='blue', label='Strategy')
        if 'benchmark_equity' in self.equity_df.columns:
            self.equity_df['benchmark_equity'].plot(ax=ax1, color='gray', alpha=0.7, label='Benchmark')
        ax1.set_title('Equity Curve')
        ax1.set_ylabel('Portfolio Value')
        ax1.legend()
        
        # 2. 回撤
        ax2 = plt.subplot2grid((5, 2), (1, 0), colspan=2)
        (self.equity_df['drawdown'] * 100).plot(ax=ax2, color='red', label='Strategy')
        if 'benchmark_drawdown' in self.equity_df.columns:
            (self.equity_df['benchmark_drawdown'] * 100).plot(ax=ax2, color='gray', alpha=0.7, label='Benchmark')
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown (%)')
        ax2.legend()
        
        # 3. 收益率分布
        ax3 = plt.subplot2grid((5, 2), (2, 0))
        sns.histplot(self.equity_df['daily_returns'] * 100, kde=True, color='blue', ax=ax3)
        ax3.set_title('Daily Returns Distribution')
        ax3.set_xlabel('Daily Return (%)')
        ax3.set_ylabel('Frequency')
        
        # 4. 月度收益率热图
        ax4 = plt.subplot2grid((5, 2), (2, 1))
        monthly_returns = self.equity_df['daily_returns'].resample('M').apply(lambda x: (1 + x).prod() - 1)
        monthly_returns_matrix = monthly_returns.groupby([monthly_returns.index.year, monthly_returns.index.month]).first().unstack()
        sns.heatmap(monthly_returns_matrix * 100, annot=True, fmt=".1f", cmap="RdYlGn", center=0, linewidths=1, ax=ax4)
        ax4.set_title('Monthly Returns (%)')
        ax4.set_xlabel('Month')
        ax4.set_ylabel('Year')
        
        # 5. 绩效指标表格
        ax5 = plt.subplot2grid((5, 2), (3, 0), colspan=2)
        ax5.axis('off')
        
        # 创建绩效指标表格
        metrics_table = [
            ['Total Return', f"{metrics.get('total_return', 0) * 100:.2f}%", 'Benchmark Return', f"{metrics.get('benchmark_total_return', 0) * 100:.2f}%"],
            ['Annual Return', f"{metrics.get('annual_return', 0) * 100:.2f}%", 'Benchmark Annual', f"{metrics.get('benchmark_annual_return', 0) * 100:.2f}%"],
            ['Sharpe Ratio', f"{metrics.get('sharpe_ratio', 0):.2f}", 'Sortino Ratio', f"{metrics.get('sortino_ratio', 0):.2f}"],
            ['Max Drawdown', f"{metrics.get('max_drawdown', 0) * 100:.2f}%", 'Calmar Ratio', f"{metrics.get('calmar_ratio', 0):.2f}"],
            ['Volatility', f"{metrics.get('volatility', 0) * 100:.2f}%", 'Beta', f"{metrics.get('beta', 0):.2f}"],
            ['Win Rate', f"{metrics.get('win_rate', 0) * 100:.2f}%", 'Profit Factor', f"{metrics.get('profit_factor', 0):.2f}"],
            ['Alpha', f"{metrics.get('alpha', 0) * 100:.2f}%", 'Information Ratio', f"{metrics.get('information_ratio', 0):.2f}"]
        ]
        
        table = ax5.table(cellText=metrics_table, loc='center', cellLoc='center', colWidths=[0.2, 0.2, 0.2, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        
        # 6. 交易分析（如果有交易数据）
        if self.trades_df is not None and not self.trades_df.empty:
            ax6 = plt.subplot2grid((5, 2), (4, 0), colspan=2)
            
            if 'direction' in self.trades_df.columns and 'price' in self.trades_df.columns and 'date' in self.trades_df.columns:
                buy_trades = self.trades_df[self.trades_df['direction'] == 'BUY']
                sell_trades = self.trades_df[self.trades_df['direction'] == 'SELL']
                
                if not buy_trades.empty:
                    ax6.scatter(buy_trades['date'], buy_trades['price'], marker='^', color='green', label='Buy', alpha=0.7)
                
                if not sell_trades.empty:
                    ax6.scatter(sell_trades['date'], sell_trades['price'], marker='v', color='red', label='Sell', alpha=0.7)
                
                ax6.set_title('Trades')
                ax6.set_ylabel('Price')
                ax6.legend()
        
        plt.tight_layout()
        
        # 保存或显示
        if output_path:
            plt.savefig(output_path)
            logger.info(f"绩效报告已保存至 {output_path}")
        else:
            plt.show()


def calculate_performance_metrics(
    equity_curve: pd.DataFrame,
    trades: Optional[pd.DataFrame] = None,
    benchmark: Optional[pd.Series] = None,
    risk_free_rate: float = 0.0
) -> Dict:
    """
    计算绩效指标的便捷函数
    
    Args:
        equity_curve: 权益曲线数据，包含日期索引和equity列
        trades: 交易记录数据，可选
        benchmark: 基准收益率序列，可选
        risk_free_rate: 无风险利率，年化，默认为0
        
    Returns:
        Dict: 绩效指标字典
    """
    analyzer = PerformanceAnalyzer(
        equity_df=equity_curve,
        trades_df=trades,
        benchmark_returns=benchmark,
        risk_free_rate=risk_free_rate
    )
    
    return analyzer.calculate_metrics()