# jdc-langgraph-agent

可复现的本地运行与部署指南。

## 环境准备

- 建议使用 Python 3.12（已在 .venv 中验证）
- 推荐使用虚拟环境（本项目默认使用 .venv）

### 本地创建虚拟环境

Windows (PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux (bash/zsh):
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 环境变量

将 .env.example 复制为 .env 并填写：
```
cp .env.example .env
```

关键变量：
- OPENAI_API_KEY
- OPENAI_MODEL
- OPENAI_BASE_URL

## 使用说明

- 快速分析（自动发现CSV/Excel，输出到 results/ 子目录）:
```
python quick_analysis.py
```

- 全库集成分析（Matplotlib/Seaborn/Plotly/pyecharts/Bokeh 全部生成，输出到 full_results/ 子目录）:
```
python full_library_analysis.py
```

- 模板化报告生成：
```
python enhanced_analysis.py
```

## 目录说明

- quick_analysis.py: 快速可视化与报告
- full_library_analysis.py: 五大可视化库全集成
- enhanced_analysis.py: 可配置模板、分目录输出
- report_builder.py: Markdown 报告模板控制器
- results/, full_results/: 运行输出（已在 .gitignore 忽略）
- .env.example: 环境变量模板
- requirements.txt: 依赖锁定（从当前 .venv 导出）
- .venv: 本地虚拟环境（未提交）

## 常见问题

- .venv 很大？可删除后通过 requirements.txt 重新创建
- 缺字体导致中文乱码？Windows 建议安装“微软雅黑”，并在 Matplotlib 中配置 SimHei/Microsoft YaHei