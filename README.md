# Dtrade - 量化交易系统

Dtrade是一个端到端的量化交易系统，能够获取历史市场数据，训练交易模型，并执行交易指令。

## 功能特点

- 手动获取日频历史市场数据
- 训练端到端交易模型，输入包括历史市场数据和持仓情况
- 模型输出交易指令，目标是最大化年化收益率
- 与券商QMT系统集成，执行实盘交易

## 项目结构

```
Dtrade/
├── config/                   # 配置文件目录
├── data/                     # 数据目录
├── src/                      # 源代码目录
│   ├── data_acquisition/     # 数据获取模块
│   ├── model/                # 模型模块
│   ├── trading/              # 交易执行模块
│   └── utils/                # 工具函数
├── notebooks/                # Jupyter笔记本目录
├── scripts/                  # 脚本目录
├── tests/                    # 测试目录
└── logs/                     # 日志目录
```

## 快速开始

1. 安装依赖：
```
pip install -r requirements.txt
```

2. 获取历史数据：
```
python scripts/fetch_data.py
```

3. 训练模型：
```
python scripts/train_model.py
```

4. 回测模型：
```
python scripts/backtest.py
```

5. 实盘交易：
```
python scripts/live_trading.py
```

## 配置说明

系统配置文件位于`config/`目录下：
- `config.yaml`: 主配置文件
- `model_config.yaml`: 模型配置
- `trading_config.yaml`: 交易配置

## 许可证

[MIT License](LICENSE)