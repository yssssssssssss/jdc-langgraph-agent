"""
相关性分析模块
探讨变量间关系强度和方向，适用于因果假设生成
支持10种图表类型，每种图表类型使用5个可视化库分别生成
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pyecharts import options as opts
from pyecharts.charts import Scatter, HeatMap, Graph
from pyecharts.globals import ThemeType
import bokeh.plotting as bk
from bokeh.models import HoverTool, ColumnDataSource, ColorBar
from bokeh.layouts import gridplot
from bokeh.transform import linear_cmap
from bokeh.palettes import Viridis256
import networkx as nx
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any
import warnings
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class CorrelationAnalyzer:
    """相关性分析器 - 支持10种图表类型，每种使用5个库生成"""
    
    # 定义10种相关性分析图表类型
    CHART_TYPES = [
        'scatter_plot',           # 散点图
        'heatmap',               # 热力图
        'bubble_chart',          # 气泡图
        'correlation_matrix',    # 相关矩阵图
        'joint_plot',           # 联合图
        'pair_plot',            # 对角图
        'regression_plot',      # 回归线图
        'correlation_network',  # 相关网络图
        'parallel_coordinates', # 平行坐标图
        'radial_correlation'    # 径向相关图
    ]
    
    LIBRARIES = ['matplotlib', 'seaborn', 'plotly', 'pyecharts', 'bokeh']
    
    def __init__(self, data: pd.DataFrame, output_dir: str):
        """
        初始化相关性分析器
        
        Args:
            data: 输入数据
            output_dir: 输出目录
        """
        self.data = data
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 图表文件存储，按库分类
        self.charts = {
            'matplotlib': [],
            'seaborn': [],
            'plotly': [],
            'pyecharts': [],
            'bokeh': []
        }
        
        # 初始化数据变量
        self.processed_data = None
        self.correlation_matrix = None
        
    def _preprocess_data(self) -> pd.DataFrame:
        """数据预处理"""
        # 选择数值列
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            raise ValueError("至少需要两列数值数据进行相关性分析")
        
        data = self.data[numeric_cols].copy()
        
        # 处理缺失值
        missing_ratio = data.isnull().sum() / len(data)
        if missing_ratio.max() > 0.05:  # 如果缺失值超过5%，删除该列
            data = data.loc[:, missing_ratio <= 0.05]
        
        # 填充剩余缺失值
        data = data.fillna(data.mean())
        
        # 标准化数据
        scaler = StandardScaler()
        data_scaled = pd.DataFrame(
            scaler.fit_transform(data),
            columns=data.columns,
            index=data.index
        )
        
        return data_scaled
    
    def _calculate_correlation_matrix(self) -> pd.DataFrame:
        """计算相关系数矩阵"""
        return self.processed_data.corr()
    
    def _get_variable_pairs(self) -> List[Tuple[str, str]]:
        """获取变量对"""
        columns = self.processed_data.columns
        pairs = []
        for i in range(len(columns)):
            for j in range(i+1, len(columns)):
                pairs.append((columns[i], columns[j]))
        return pairs
    
    def _create_network_data(self, threshold: float = 0.3) -> Tuple[List, List]:
        """创建网络图数据"""
        corr_matrix = self.correlation_matrix
        nodes = []
        edges = []
        
        # 创建节点
        for col in corr_matrix.columns:
            nodes.append({"name": col, "symbolSize": 20})
        
        # 创建边
        for i, col1 in enumerate(corr_matrix.columns):
            for j, col2 in enumerate(corr_matrix.columns):
                if i < j:  # 避免重复
                    corr_val = corr_matrix.loc[col1, col2]
                    if abs(corr_val) >= threshold:
                        edges.append({
                            "source": col1,
                            "target": col2,
                            "value": abs(corr_val),
                            "lineStyle": {"width": abs(corr_val) * 5}
                        })
        
        return nodes, edges
    
    # ==================== 散点图 ====================
    def create_scatter_plot_matplotlib(self, x_col: str, y_col: str) -> str:
        """使用Matplotlib创建散点图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        x_data = self.processed_data[x_col]
        y_data = self.processed_data[y_col]
        
        ax.scatter(x_data, y_data, alpha=0.6, s=50)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f'散点图: {x_col} vs {y_col}')
        ax.grid(True, alpha=0.3)
        
        # 添加相关系数
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        ax.text(0.05, 0.95, f'相关系数: {corr_val:.3f}', 
                transform=ax.transAxes, bbox=dict(boxstyle="round", facecolor='wheat'))
        
        filename = f"scatter_plot_{x_col}_{y_col}_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_scatter_plot_seaborn(self, x_col: str, y_col: str) -> str:
        """使用Seaborn创建散点图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.scatterplot(data=self.processed_data, x=x_col, y=y_col, ax=ax)
        ax.set_title(f'散点图: {x_col} vs {y_col}')
        
        # 添加相关系数
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        ax.text(0.05, 0.95, f'相关系数: {corr_val:.3f}', 
                transform=ax.transAxes, bbox=dict(boxstyle="round", facecolor='lightblue'))
        
        filename = f"scatter_plot_{x_col}_{y_col}_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_scatter_plot_plotly(self, x_col: str, y_col: str) -> str:
        """使用Plotly创建散点图"""
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        
        fig = px.scatter(
            self.processed_data, 
            x=x_col, 
            y=y_col,
            title=f'散点图: {x_col} vs {y_col} (相关系数: {corr_val:.3f})',
            hover_data=[x_col, y_col]
        )
        
        fig.update_layout(
            width=800,
            height=600,
            showlegend=False
        )
        
        filename = f"scatter_plot_{x_col}_{y_col}_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_scatter_plot_pyecharts(self, x_col: str, y_col: str) -> str:
        """使用Pyecharts创建散点图"""
        data_pairs = list(zip(self.processed_data[x_col], self.processed_data[y_col]))
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        
        scatter = (
            Scatter()
            .add_xaxis([float(x) for x, y in data_pairs])
            .add_yaxis(
                f"{y_col}",
                [float(y) for x, y in data_pairs],
                symbol_size=8
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"散点图: {x_col} vs {y_col} (相关系数: {corr_val:.3f})"),
                xaxis_opts=opts.AxisOpts(name=x_col),
                yaxis_opts=opts.AxisOpts(name=y_col),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = f"scatter_plot_{x_col}_{y_col}_pyecharts.html"
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        return str(filepath)
    
    def create_scatter_plot_bokeh(self, x_col: str, y_col: str) -> str:
        """使用Bokeh创建散点图"""
        source = ColumnDataSource(data=dict(
            x=self.processed_data[x_col],
            y=self.processed_data[y_col]
        ))
        
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        
        p = bk.figure(
            title=f"散点图: {x_col} vs {y_col} (相关系数: {corr_val:.3f})",
            x_axis_label=x_col,
            y_axis_label=y_col,
            width=800,
            height=600
        )
        
        p.circle('x', 'y', source=source, size=8, alpha=0.6)
        
        hover = HoverTool(tooltips=[(x_col, '@x'), (y_col, '@y')])
        p.add_tools(hover)
        
        filename = f"scatter_plot_{x_col}_{y_col}_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p)
        return str(filepath)
    
    # ==================== 热力图 ====================
    def create_heatmap_matplotlib(self) -> str:
        """使用Matplotlib创建热力图"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(self.correlation_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        
        # 设置刻度标签
        ax.set_xticks(range(len(self.correlation_matrix.columns)))
        ax.set_yticks(range(len(self.correlation_matrix.columns)))
        ax.set_xticklabels(self.correlation_matrix.columns, rotation=45, ha='right')
        ax.set_yticklabels(self.correlation_matrix.columns)
        
        # 添加数值标签
        for i in range(len(self.correlation_matrix.columns)):
            for j in range(len(self.correlation_matrix.columns)):
                text = ax.text(j, i, f'{self.correlation_matrix.iloc[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
        
        ax.set_title('相关性热力图')
        plt.colorbar(im, ax=ax)
        
        filename = "heatmap_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_heatmap_seaborn(self) -> str:
        """使用Seaborn创建热力图"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(
            self.correlation_matrix,
            annot=True,
            cmap='coolwarm',
            center=0,
            square=True,
            fmt='.2f',
            ax=ax
        )
        
        ax.set_title('相关性热力图')
        
        filename = "heatmap_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_heatmap_plotly(self) -> str:
        """使用Plotly创建热力图"""
        fig = go.Figure(data=go.Heatmap(
            z=self.correlation_matrix.values,
            x=self.correlation_matrix.columns,
            y=self.correlation_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=self.correlation_matrix.values,
            texttemplate="%{text:.2f}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title='相关性热力图',
            width=800,
            height=600
        )
        
        filename = "heatmap_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_heatmap_pyecharts(self) -> str:
        """使用Pyecharts创建热力图"""
        # 准备数据
        data = []
        for i, row_name in enumerate(self.correlation_matrix.index):
            for j, col_name in enumerate(self.correlation_matrix.columns):
                data.append([j, i, round(self.correlation_matrix.iloc[i, j], 3)])
        
        heatmap = (
            HeatMap()
            .add_xaxis(list(self.correlation_matrix.columns))
            .add_yaxis(
                "相关系数",
                list(self.correlation_matrix.index),
                data,
                label_opts=opts.LabelOpts(is_show=True, position="inside")
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title="相关性热力图"),
                visualmap_opts=opts.VisualMapOpts(
                    min_=-1,
                    max_=1,
                    is_calculable=True,
                    orient="horizontal",
                    pos_left="center",
                    pos_bottom="15%"
                ),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = "heatmap_pyecharts.html"
        filepath = self.output_dir / filename
        heatmap.render(str(filepath))
        return str(filepath)
    
    def create_heatmap_bokeh(self) -> str:
        """使用Bokeh创建热力图"""
        # 准备数据
        corr_data = self.correlation_matrix
        x_labels = list(corr_data.columns)
        y_labels = list(corr_data.index)
        
        # 创建数据源
        x, y, colors, alphas, corr_values = [], [], [], [], []
        for i, y_label in enumerate(y_labels):
            for j, x_label in enumerate(x_labels):
                x.append(x_label)
                y.append(y_label)
                corr_val = corr_data.loc[y_label, x_label]
                colors.append(corr_val)
                alphas.append(abs(corr_val))
                corr_values.append(corr_val)
        
        source = ColumnDataSource(data=dict(
            x=x, y=y, colors=colors, alphas=alphas, corr_values=corr_values
        ))
        
        p = bk.figure(
            title="相关性热力图",
            x_range=x_labels,
            y_range=list(reversed(y_labels)),
            x_axis_location="above",
            width=800,
            height=600,
            toolbar_location='below'
        )
        
        mapper = linear_cmap(field_name='colors', palette=Viridis256, low=-1, high=1)
        
        p.rect(x="x", y="y", width=1, height=1, source=source,
               fill_color=mapper, line_color=None, alpha="alphas")
        
        color_bar = ColorBar(color_mapper=mapper['transform'], width=8, location=(0,0))
        p.add_layout(color_bar, 'right')
        
        filename = "heatmap_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p)
        return str(filepath)
    
    # ==================== 气泡图 ====================
    def create_bubble_chart_matplotlib(self, x_col: str, y_col: str, size_col: str) -> str:
        """使用Matplotlib创建气泡图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        x_data = self.processed_data[x_col]
        y_data = self.processed_data[y_col]
        size_data = np.abs(self.processed_data[size_col]) * 100  # 调整大小
        
        scatter = ax.scatter(x_data, y_data, s=size_data, alpha=0.6, c=size_data, cmap='viridis')
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f'气泡图: {x_col} vs {y_col} (大小: {size_col})')
        
        plt.colorbar(scatter, ax=ax, label=size_col)
        
        filename = f"bubble_chart_{x_col}_{y_col}_{size_col}_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_bubble_chart_seaborn(self, x_col: str, y_col: str, size_col: str) -> str:
        """使用Seaborn创建气泡图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 创建临时数据框
        plot_data = self.processed_data[[x_col, y_col, size_col]].copy()
        plot_data[f'{size_col}_abs'] = np.abs(plot_data[size_col]) * 100
        
        sns.scatterplot(
            data=plot_data,
            x=x_col,
            y=y_col,
            size=f'{size_col}_abs',
            sizes=(50, 500),
            alpha=0.6,
            ax=ax
        )
        
        ax.set_title(f'气泡图: {x_col} vs {y_col} (大小: {size_col})')
        
        filename = f"bubble_chart_{x_col}_{y_col}_{size_col}_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_bubble_chart_plotly(self, x_col: str, y_col: str, size_col: str) -> str:
        """使用Plotly创建气泡图"""
        fig = px.scatter(
            self.processed_data,
            x=x_col,
            y=y_col,
            size=np.abs(self.processed_data[size_col]),
            title=f'气泡图: {x_col} vs {y_col} (大小: {size_col})',
            hover_data=[x_col, y_col, size_col]
        )
        
        fig.update_layout(width=800, height=600)
        
        filename = f"bubble_chart_{x_col}_{y_col}_{size_col}_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_bubble_chart_pyecharts(self, x_col: str, y_col: str, size_col: str) -> str:
        """使用Pyecharts创建气泡图"""
        data = []
        for i in range(len(self.processed_data)):
            x_val = float(self.processed_data[x_col].iloc[i])
            y_val = float(self.processed_data[y_col].iloc[i])
            size_val = float(abs(self.processed_data[size_col].iloc[i]) * 20)  # 调整大小
            data.append([x_val, y_val, size_val])
        
        scatter = (
            Scatter()
            .add_xaxis([d[0] for d in data])
            .add_yaxis(
                f"{y_col}",
                data,
                symbol_size=lambda x: x[2] if len(x) > 2 else 10
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"气泡图: {x_col} vs {y_col} (大小: {size_col})"),
                xaxis_opts=opts.AxisOpts(name=x_col),
                yaxis_opts=opts.AxisOpts(name=y_col),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = f"bubble_chart_{x_col}_{y_col}_{size_col}_pyecharts.html"
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        return str(filepath)
    
    def create_bubble_chart_bokeh(self, x_col: str, y_col: str, size_col: str) -> str:
        """使用Bokeh创建气泡图"""
        source = ColumnDataSource(data=dict(
            x=self.processed_data[x_col],
            y=self.processed_data[y_col],
            size=np.abs(self.processed_data[size_col]) * 20
        ))
        
        p = bk.figure(
            title=f"气泡图: {x_col} vs {y_col} (大小: {size_col})",
            x_axis_label=x_col,
            y_axis_label=y_col,
            width=800,
            height=600
        )
        
        p.circle('x', 'y', size='size', source=source, alpha=0.6)
        
        filename = f"bubble_chart_{x_col}_{y_col}_{size_col}_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p)
        return str(filepath)
    
    # ==================== 相关矩阵图 ====================
    def create_correlation_matrix_matplotlib(self) -> str:
        """使用Matplotlib创建相关矩阵图"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 创建热力图
        im = ax.imshow(self.correlation_matrix, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
        
        # 设置刻度
        ax.set_xticks(range(len(self.correlation_matrix.columns)))
        ax.set_yticks(range(len(self.correlation_matrix.columns)))
        ax.set_xticklabels(self.correlation_matrix.columns, rotation=45, ha='right')
        ax.set_yticklabels(self.correlation_matrix.columns)
        
        # 添加数值标签和显著性标记
        for i in range(len(self.correlation_matrix.columns)):
            for j in range(len(self.correlation_matrix.columns)):
                corr_val = self.correlation_matrix.iloc[i, j]
                color = 'white' if abs(corr_val) > 0.5 else 'black'
                significance = '***' if abs(corr_val) > 0.7 else '**' if abs(corr_val) > 0.5 else '*' if abs(corr_val) > 0.3 else ''
                text = ax.text(j, i, f'{corr_val:.2f}\n{significance}',
                             ha="center", va="center", color=color, fontsize=8)
        
        ax.set_title('相关矩阵图 (***>0.7, **>0.5, *>0.3)')
        plt.colorbar(im, ax=ax)
        
        filename = "correlation_matrix_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_correlation_matrix_seaborn(self) -> str:
        """使用Seaborn创建相关矩阵图"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 创建掩码，隐藏上三角
        mask = np.triu(np.ones_like(self.correlation_matrix, dtype=bool))
        
        sns.heatmap(
            self.correlation_matrix,
            mask=mask,
            annot=True,
            cmap='RdYlBu_r',
            center=0,
            square=True,
            fmt='.2f',
            cbar_kws={"shrink": .8},
            ax=ax
        )
        
        ax.set_title('相关矩阵图 (下三角)')
        
        filename = "correlation_matrix_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_correlation_matrix_plotly(self) -> str:
        """使用Plotly创建相关矩阵图"""
        # 创建显著性标记
        significance_text = []
        for i in range(len(self.correlation_matrix)):
            row = []
            for j in range(len(self.correlation_matrix.columns)):
                corr_val = self.correlation_matrix.iloc[i, j]
                significance = '***' if abs(corr_val) > 0.7 else '**' if abs(corr_val) > 0.5 else '*' if abs(corr_val) > 0.3 else ''
                row.append(f'{corr_val:.2f}<br>{significance}')
            significance_text.append(row)
        
        fig = go.Figure(data=go.Heatmap(
            z=self.correlation_matrix.values,
            x=self.correlation_matrix.columns,
            y=self.correlation_matrix.columns,
            colorscale='RdYlBu',
            zmid=0,
            text=significance_text,
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title='相关矩阵图 (***>0.7, **>0.5, *>0.3)',
            width=800,
            height=600
        )
        
        filename = "correlation_matrix_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_correlation_matrix_pyecharts(self) -> str:
        """使用Pyecharts创建相关矩阵图"""
        # 准备数据，添加显著性标记
        data = []
        for i, row_name in enumerate(self.correlation_matrix.index):
            for j, col_name in enumerate(self.correlation_matrix.columns):
                corr_val = self.correlation_matrix.iloc[i, j]
                significance = '***' if abs(corr_val) > 0.7 else '**' if abs(corr_val) > 0.5 else '*' if abs(corr_val) > 0.3 else ''
                data.append([j, i, round(corr_val, 3), significance])
        
        heatmap = (
            HeatMap()
            .add_xaxis(list(self.correlation_matrix.columns))
            .add_yaxis(
                "相关系数",
                list(self.correlation_matrix.index),
                [[d[0], d[1], d[2]] for d in data],
                label_opts=opts.LabelOpts(
                    is_show=True, 
                    position="inside",
                    formatter="{c}"
                )
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title="相关矩阵图 (***>0.7, **>0.5, *>0.3)"),
                visualmap_opts=opts.VisualMapOpts(
                    min_=-1,
                    max_=1,
                    is_calculable=True,
                    orient="horizontal",
                    pos_left="center",
                    pos_bottom="15%"
                ),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = "correlation_matrix_pyecharts.html"
        filepath = self.output_dir / filename
        heatmap.render(str(filepath))
        return str(filepath)
    
    def create_correlation_matrix_bokeh(self) -> str:
        """使用Bokeh创建相关矩阵图"""
        # 准备数据
        corr_data = self.correlation_matrix
        x_labels = list(corr_data.columns)
        y_labels = list(corr_data.index)
        
        x, y, colors, corr_values, significance = [], [], [], [], []
        for i, y_label in enumerate(y_labels):
            for j, x_label in enumerate(x_labels):
                x.append(x_label)
                y.append(y_label)
                corr_val = corr_data.loc[y_label, x_label]
                colors.append(corr_val)
                corr_values.append(f'{corr_val:.3f}')
                sig = '***' if abs(corr_val) > 0.7 else '**' if abs(corr_val) > 0.5 else '*' if abs(corr_val) > 0.3 else ''
                significance.append(sig)
        
        source = ColumnDataSource(data=dict(
            x=x, y=y, colors=colors, corr_values=corr_values, significance=significance
        ))
        
        p = bk.figure(
            title="相关矩阵图 (***>0.7, **>0.5, *>0.3)",
            x_range=x_labels,
            y_range=list(reversed(y_labels)),
            x_axis_location="above",
            width=800,
            height=600,
            toolbar_location='below'
        )
        
        mapper = linear_cmap(field_name='colors', palette='RdYlBu11', low=-1, high=1)
        
        p.rect(x="x", y="y", width=1, height=1, source=source,
               fill_color=mapper, line_color=None)
        
        # 添加文本标签
        from bokeh.models import LabelSet
        labels = LabelSet(x='x', y='y', text='corr_values', level='glyph',
                         x_offset=0, y_offset=0, source=source, render_mode='canvas',
                         text_align='center', text_baseline='middle')
        p.add_layout(labels)
        
        color_bar = ColorBar(color_mapper=mapper['transform'], width=8, location=(0,0))
        p.add_layout(color_bar, 'right')
        
        filename = "correlation_matrix_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p)
        return str(filepath)
    
    # ==================== 联合图 ====================
    def create_joint_plot_matplotlib(self, x_col: str, y_col: str) -> str:
        """使用Matplotlib创建联合图"""
        fig = plt.figure(figsize=(10, 10))
        
        # 创建网格布局
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        ax_main = fig.add_subplot(gs[1:, :-1])
        ax_top = fig.add_subplot(gs[0, :-1], sharex=ax_main)
        ax_right = fig.add_subplot(gs[1:, -1], sharey=ax_main)
        
        x_data = self.processed_data[x_col]
        y_data = self.processed_data[y_col]
        
        # 主散点图
        ax_main.scatter(x_data, y_data, alpha=0.6)
        ax_main.set_xlabel(x_col)
        ax_main.set_ylabel(y_col)
        
        # 顶部直方图
        ax_top.hist(x_data, bins=30, alpha=0.7, color='skyblue')
        ax_top.set_ylabel('频数')
        ax_top.tick_params(labelbottom=False)
        
        # 右侧直方图
        ax_right.hist(y_data, bins=30, alpha=0.7, color='lightcoral', orientation='horizontal')
        ax_right.set_xlabel('频数')
        ax_right.tick_params(labelleft=False)
        
        # 添加相关系数
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        fig.suptitle(f'联合图: {x_col} vs {y_col} (相关系数: {corr_val:.3f})')
        
        filename = f"joint_plot_{x_col}_{y_col}_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_joint_plot_seaborn(self, x_col: str, y_col: str) -> str:
        """使用Seaborn创建联合图"""
        g = sns.jointplot(
            data=self.processed_data,
            x=x_col,
            y=y_col,
            kind='scatter',
            marginal_kws=dict(bins=30)
        )
        
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        g.fig.suptitle(f'联合图: {x_col} vs {y_col} (相关系数: {corr_val:.3f})', y=1.02)
        
        filename = f"joint_plot_{x_col}_{y_col}_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_joint_plot_plotly(self, x_col: str, y_col: str) -> str:
        """使用Plotly创建联合图"""
        from plotly.subplots import make_subplots
        
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            column_widths=[0.7, 0.3],
            row_heights=[0.3, 0.7],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, None]],
            subplot_titles=[f'{x_col} 分布', f'{y_col} 分布', f'散点图 (相关系数: {corr_val:.3f})']
        )
        
        # 主散点图
        fig.add_trace(
            go.Scatter(
                x=self.processed_data[x_col],
                y=self.processed_data[y_col],
                mode='markers',
                name='数据点',
                marker=dict(size=6, opacity=0.6)
            ),
            row=2, col=1
        )
        
        # 顶部直方图
        fig.add_trace(
            go.Histogram(
                x=self.processed_data[x_col],
                name=f'{x_col} 分布',
                nbinsx=30,
                marker_color='skyblue'
            ),
            row=1, col=1
        )
        
        # 右侧直方图
        fig.add_trace(
            go.Histogram(
                y=self.processed_data[y_col],
                name=f'{y_col} 分布',
                nbinsy=30,
                marker_color='lightcoral'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title=f'联合图: {x_col} vs {y_col}',
            showlegend=False,
            width=800,
            height=800
        )
        
        filename = f"joint_plot_{x_col}_{y_col}_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_joint_plot_pyecharts(self, x_col: str, y_col: str) -> str:
        """使用Pyecharts创建联合图（简化版散点图）"""
        data_pairs = list(zip(self.processed_data[x_col], self.processed_data[y_col]))
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        
        scatter = (
            Scatter()
            .add_xaxis([float(x) for x, y in data_pairs])
            .add_yaxis(
                f"{y_col}",
                [float(y) for x, y in data_pairs],
                symbol_size=8
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"联合图: {x_col} vs {y_col} (相关系数: {corr_val:.3f})"),
                xaxis_opts=opts.AxisOpts(name=x_col),
                yaxis_opts=opts.AxisOpts(name=y_col),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = f"joint_plot_{x_col}_{y_col}_pyecharts.html"
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        return str(filepath)
    
    def create_joint_plot_bokeh(self, x_col: str, y_col: str) -> str:
        """使用Bokeh创建联合图"""
        from bokeh.layouts import gridplot
        
        x_data = self.processed_data[x_col]
        y_data = self.processed_data[y_col]
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        
        # 主散点图
        p_main = bk.figure(
            title=f"联合图: {x_col} vs {y_col} (相关系数: {corr_val:.3f})",
            x_axis_label=x_col,
            y_axis_label=y_col,
            width=400,
            height=400
        )
        p_main.circle(x_data, y_data, size=6, alpha=0.6)
        
        # 顶部直方图
        hist_top, edges_top = np.histogram(x_data, bins=30)
        p_top = bk.figure(
            title=f"{x_col} 分布",
            x_range=p_main.x_range,
            width=400,
            height=200
        )
        p_top.quad(top=hist_top, bottom=0, left=edges_top[:-1], right=edges_top[1:], alpha=0.7)
        
        # 右侧直方图
        hist_right, edges_right = np.histogram(y_data, bins=30)
        p_right = bk.figure(
            title=f"{y_col} 分布",
            y_range=p_main.y_range,
            width=200,
            height=400
        )
        p_right.quad(left=0, right=hist_right, bottom=edges_right[:-1], top=edges_right[1:], alpha=0.7)
        
        # 组合布局
        layout = gridplot([[p_top, None], [p_main, p_right]])
        
        filename = f"joint_plot_{x_col}_{y_col}_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(layout)
        return str(filepath)
    
    # ==================== 对角图 ====================
    def create_pair_plot_matplotlib(self) -> str:
        """使用Matplotlib创建对角图"""
        n_vars = len(self.processed_data.columns)
        fig, axes = plt.subplots(n_vars, n_vars, figsize=(15, 15))
        
        for i, col1 in enumerate(self.processed_data.columns):
            for j, col2 in enumerate(self.processed_data.columns):
                ax = axes[i, j]
                
                if i == j:
                    # 对角线：直方图
                    ax.hist(self.processed_data[col1], bins=20, alpha=0.7)
                    ax.set_title(f'{col1} 分布')
                else:
                    # 非对角线：散点图
                    ax.scatter(self.processed_data[col2], self.processed_data[col1], alpha=0.6, s=20)
                    corr_val = self.correlation_matrix.loc[col1, col2]
                    ax.text(0.05, 0.95, f'r={corr_val:.2f}', transform=ax.transAxes,
                           bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))
                
                if i == n_vars - 1:
                    ax.set_xlabel(col2)
                if j == 0:
                    ax.set_ylabel(col1)
        
        plt.suptitle('对角图 - 变量间关系矩阵')
        plt.tight_layout()
        
        filename = "pair_plot_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_pair_plot_seaborn(self) -> str:
        """使用Seaborn创建对角图"""
        g = sns.pairplot(self.processed_data, diag_kind='hist', plot_kws={'alpha': 0.6})
        g.fig.suptitle('对角图 - 变量间关系矩阵', y=1.02)
        
        filename = "pair_plot_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_pair_plot_plotly(self) -> str:
        """使用Plotly创建对角图"""
        fig = px.scatter_matrix(
            self.processed_data,
            title='对角图 - 变量间关系矩阵'
        )
        
        fig.update_layout(width=800, height=800)
        
        filename = "pair_plot_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_pair_plot_pyecharts(self) -> str:
        """使用Pyecharts创建对角图（简化版相关矩阵）"""
        # 由于pyecharts不直接支持对角图，创建相关矩阵作为替代
        data = []
        for i, row_name in enumerate(self.correlation_matrix.index):
            for j, col_name in enumerate(self.correlation_matrix.columns):
                data.append([j, i, round(self.correlation_matrix.iloc[i, j], 3)])
        
        heatmap = (
            HeatMap()
            .add_xaxis(list(self.correlation_matrix.columns))
            .add_yaxis(
                "相关系数",
                list(self.correlation_matrix.index),
                data,
                label_opts=opts.LabelOpts(is_show=True, position="inside")
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title="对角图 - 变量间关系矩阵"),
                visualmap_opts=opts.VisualMapOpts(
                    min_=-1,
                    max_=1,
                    is_calculable=True,
                    orient="horizontal",
                    pos_left="center",
                    pos_bottom="15%"
                ),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = "pair_plot_pyecharts.html"
        filepath = self.output_dir / filename
        heatmap.render(str(filepath))
        return str(filepath)
    
    def create_pair_plot_bokeh(self) -> str:
        """使用Bokeh创建对角图"""
        from bokeh.layouts import gridplot
        
        n_vars = len(self.processed_data.columns)
        plots = []
        
        for i, col1 in enumerate(self.processed_data.columns):
            row_plots = []
            for j, col2 in enumerate(self.processed_data.columns):
                if i == j:
                    # 对角线：直方图
                    hist, edges = np.histogram(self.processed_data[col1], bins=20)
                    p = bk.figure(
                        title=f'{col1} 分布',
                        width=200,
                        height=200
                    )
                    p.quad(top=hist, bottom=0, left=edges[:-1], right=edges[1:], alpha=0.7)
                else:
                    # 非对角线：散点图
                    p = bk.figure(
                        title=f'{col1} vs {col2}',
                        width=200,
                        height=200
                    )
                    p.circle(self.processed_data[col2], self.processed_data[col1], size=4, alpha=0.6)
                
                row_plots.append(p)
            plots.append(row_plots)
        
        layout = gridplot(plots)
        
        filename = "pair_plot_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(layout)
        return str(filepath)
    
    # ==================== 回归线图 ====================
    def create_regression_plot_matplotlib(self, x_col: str, y_col: str) -> str:
        """使用Matplotlib创建回归线图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        x_data = self.processed_data[x_col]
        y_data = self.processed_data[y_col]
        
        # 散点图
        ax.scatter(x_data, y_data, alpha=0.6, s=50)
        
        # 拟合回归线
        z = np.polyfit(x_data, y_data, 1)
        p = np.poly1d(z)
        ax.plot(x_data, p(x_data), "r--", alpha=0.8, linewidth=2)
        
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        
        # 添加统计信息
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        r_squared = corr_val ** 2
        ax.text(0.05, 0.95, f'相关系数: {corr_val:.3f}\nR²: {r_squared:.3f}', 
                transform=ax.transAxes, bbox=dict(boxstyle="round", facecolor='wheat'))
        
        ax.set_title(f'回归线图: {x_col} vs {y_col}')
        ax.grid(True, alpha=0.3)
        
        filename = f"regression_plot_{x_col}_{y_col}_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_regression_plot_seaborn(self, x_col: str, y_col: str) -> str:
        """使用Seaborn创建回归线图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.regplot(data=self.processed_data, x=x_col, y=y_col, ax=ax, scatter_kws={'alpha': 0.6})
        
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        r_squared = corr_val ** 2
        ax.text(0.05, 0.95, f'相关系数: {corr_val:.3f}\nR²: {r_squared:.3f}', 
                transform=ax.transAxes, bbox=dict(boxstyle="round", facecolor='lightblue'))
        
        ax.set_title(f'回归线图: {x_col} vs {y_col}')
        
        filename = f"regression_plot_{x_col}_{y_col}_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_regression_plot_plotly(self, x_col: str, y_col: str) -> str:
        """使用Plotly创建回归线图"""
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        r_squared = corr_val ** 2
        
        fig = px.scatter(
            self.processed_data,
            x=x_col,
            y=y_col,
            trendline="ols",
            title=f'回归线图: {x_col} vs {y_col} (相关系数: {corr_val:.3f}, R²: {r_squared:.3f})'
        )
        
        fig.update_layout(width=800, height=600)
        
        filename = f"regression_plot_{x_col}_{y_col}_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_regression_plot_pyecharts(self, x_col: str, y_col: str) -> str:
        """使用Pyecharts创建回归线图"""
        x_data = self.processed_data[x_col].values
        y_data = self.processed_data[y_col].values
        
        # 计算回归线
        z = np.polyfit(x_data, y_data, 1)
        p = np.poly1d(z)
        x_sorted = np.sort(x_data)
        y_reg = p(x_sorted)
        
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        r_squared = corr_val ** 2
        
        scatter = (
            Scatter()
            .add_xaxis([float(x) for x in x_data])
            .add_yaxis(
                "数据点",
                [float(y) for y in y_data],
                symbol_size=8
            )
            .add_yaxis(
                "回归线",
                [float(y) for y in y_reg],
                is_smooth=True,
                symbol_size=0,
                linestyle_opts=opts.LineStyleOpts(width=3, color="red")
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"回归线图: {x_col} vs {y_col} (r={corr_val:.3f}, R²={r_squared:.3f})"),
                xaxis_opts=opts.AxisOpts(name=x_col),
                yaxis_opts=opts.AxisOpts(name=y_col),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = f"regression_plot_{x_col}_{y_col}_pyecharts.html"
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        return str(filepath)
    
    def create_regression_plot_bokeh(self, x_col: str, y_col: str) -> str:
        """使用Bokeh创建回归线图"""
        x_data = self.processed_data[x_col]
        y_data = self.processed_data[y_col]
        
        # 计算回归线
        z = np.polyfit(x_data, y_data, 1)
        p = np.poly1d(z)
        x_sorted = np.sort(x_data)
        y_reg = p(x_sorted)
        
        corr_val = self.correlation_matrix.loc[x_col, y_col]
        r_squared = corr_val ** 2
        
        p_plot = bk.figure(
            title=f"回归线图: {x_col} vs {y_col} (r={corr_val:.3f}, R²={r_squared:.3f})",
            x_axis_label=x_col,
            y_axis_label=y_col,
            width=800,
            height=600
        )
        
        # 散点
        p_plot.circle(x_data, y_data, size=8, alpha=0.6, color='blue')
        
        # 回归线
        p_plot.line(x_sorted, y_reg, line_width=3, color='red', alpha=0.8)
        
        filename = f"regression_plot_{x_col}_{y_col}_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p_plot)
        return str(filepath)
    
    # ==================== 相关网络图 ====================
    def create_correlation_network_matplotlib(self) -> str:
        """使用Matplotlib创建相关网络图"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 创建网络图
        G = nx.Graph()
        
        # 添加节点
        for col in self.correlation_matrix.columns:
            G.add_node(col)
        
        # 添加边（相关性阈值 > 0.3）
        threshold = 0.3
        for i, col1 in enumerate(self.correlation_matrix.columns):
            for j, col2 in enumerate(self.correlation_matrix.columns):
                if i < j:
                    corr_val = abs(self.correlation_matrix.loc[col1, col2])
                    if corr_val >= threshold:
                        G.add_edge(col1, col2, weight=corr_val)
        
        # 布局
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=1000, alpha=0.8, ax=ax)
        
        # 绘制边
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, width=[w*5 for w in weights], 
                              alpha=0.6, edge_color=weights, 
                              edge_cmap=plt.cm.Blues, ax=ax)
        
        # 绘制标签
        nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
        
        ax.set_title(f'相关网络图 (阈值 > {threshold})')
        ax.axis('off')
        
        filename = "correlation_network_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_correlation_network_seaborn(self) -> str:
        """使用Seaborn创建相关网络图（使用clustermap）"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 使用clustermap显示聚类的相关性
        g = sns.clustermap(
            self.correlation_matrix,
            annot=True,
            cmap='RdYlBu_r',
            center=0,
            square=True,
            fmt='.2f',
            cbar_kws={"shrink": .8}
        )
        
        g.fig.suptitle('相关网络图 (聚类热力图)', y=1.02)
        
        filename = "correlation_network_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_correlation_network_plotly(self) -> str:
        """使用Plotly创建相关网络图"""
        # 创建网络数据
        nodes, edges = self._create_network_data(threshold=0.3)
        
        # 计算节点位置（简单圆形布局）
        n_nodes = len(nodes)
        angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
        node_positions = {}
        for i, node in enumerate(nodes):
            node_positions[node['name']] = (np.cos(angles[i]), np.sin(angles[i]))
        
        # 创建边的轨迹
        edge_x = []
        edge_y = []
        for edge in edges:
            x0, y0 = node_positions[edge['source']]
            x1, y1 = node_positions[edge['target']]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=2, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
        
        # 创建节点的轨迹
        node_x = []
        node_y = []
        node_text = []
        for node in nodes:
            x, y = node_positions[node['name']]
            node_x.append(x)
            node_y.append(y)
            node_text.append(node['name'])
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            text=node_text,
            textposition="middle center",
            marker=dict(
                showscale=True,
                colorscale='YlGnBu',
                reversescale=True,
                color=[],
                size=30,
                colorbar=dict(
                    thickness=15,
                    len=0.5,
                    x=1.02,
                    title="连接数"
                ),
                line=dict(width=2)
            )
        )
        
        # 计算节点连接数
        node_adjacencies = []
        for node in nodes:
            adjacencies = sum([1 for edge in edges if edge['source'] == node['name'] or edge['target'] == node['name']])
            node_adjacencies.append(adjacencies)
        
        node_trace.marker.color = node_adjacencies
        
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='相关网络图 (阈值 > 0.3)',
                           titlefont_size=16,
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=20,l=5,r=5,t=40),
                           annotations=[ dict(
                               text="节点大小表示变量，边的粗细表示相关强度",
                               showarrow=False,
                               xref="paper", yref="paper",
                               x=0.005, y=-0.002,
                               xanchor='left', yanchor='bottom',
                               font=dict(color="black", size=12)
                           )],
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                       )
        
        filename = "correlation_network_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_correlation_network_pyecharts(self) -> str:
        """使用Pyecharts创建相关网络图"""
        nodes, edges = self._create_network_data(threshold=0.3)
        
        graph = (
            Graph()
            .add(
                "",
                nodes,
                edges,
                repulsion=4000,
                linestyle_opts=opts.LineStyleOpts(curve=0.3),
                label_opts=opts.LabelOpts(is_show=True),
            )
            .set_global_opts(
                title_opts=opts.TitleOpts(title="相关网络图 (阈值 > 0.3)"),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = "correlation_network_pyecharts.html"
        filepath = self.output_dir / filename
        graph.render(str(filepath))
        return str(filepath)
    
    def create_correlation_network_bokeh(self) -> str:
        """使用Bokeh创建相关网络图"""
        from bokeh.models import GraphRenderer, StaticLayoutProvider, Oval
        from bokeh.palettes import Spectral4
        
        # 创建网络数据
        threshold = 0.3
        nodes = list(self.correlation_matrix.columns)
        edges_start = []
        edges_end = []
        
        for i, col1 in enumerate(self.correlation_matrix.columns):
            for j, col2 in enumerate(self.correlation_matrix.columns):
                if i < j:
                    corr_val = abs(self.correlation_matrix.loc[col1, col2])
                    if corr_val >= threshold:
                        edges_start.append(i)
                        edges_end.append(j)
        
        # 计算节点位置
        n_nodes = len(nodes)
        angles = np.linspace(0, 2*np.pi, n_nodes, endpoint=False)
        x_pos = [np.cos(angle) for angle in angles]
        y_pos = [np.sin(angle) for angle in angles]
        
        p = bk.figure(
            title="相关网络图 (阈值 > 0.3)",
            x_range=(-1.5, 1.5),
            y_range=(-1.5, 1.5),
            width=800,
            height=600
        )
        
        graph_renderer = GraphRenderer()
        
        # 节点数据
        graph_renderer.node_renderer.data_source.data = dict(
            index=list(range(n_nodes)),
            names=nodes,
            x=x_pos,
            y=y_pos,
            colors=Spectral4[:n_nodes] if n_nodes <= 4 else (Spectral4 * (n_nodes // 4 + 1))[:n_nodes]
        )
        
        # 边数据
        graph_renderer.edge_renderer.data_source.data = dict(
            start=edges_start,
            end=edges_end
        )
        
        # 设置布局
        graph_layout = dict(zip(range(n_nodes), zip(x_pos, y_pos)))
        graph_renderer.layout_provider = StaticLayoutProvider(graph_layout=graph_layout)
        
        # 节点样式
        graph_renderer.node_renderer.glyph = Oval(height=0.2, width=0.2, fill_color="colors")
        
        p.renderers.append(graph_renderer)
        
        filename = "correlation_network_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p)
        return str(filepath)
    
    # ==================== 平行坐标图 ====================
    def create_parallel_coordinates_matplotlib(self) -> str:
        """使用Matplotlib创建平行坐标图"""
        from pandas.plotting import parallel_coordinates
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 添加一个分类列用于着色
        plot_data = self.processed_data.copy()
        plot_data['cluster'] = pd.cut(plot_data.iloc[:, 0], bins=3, labels=['低', '中', '高'])
        
        parallel_coordinates(plot_data, 'cluster', ax=ax, alpha=0.6)
        ax.set_title('平行坐标图')
        ax.legend(loc='upper right')
        
        filename = "parallel_coordinates_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_parallel_coordinates_seaborn(self) -> str:
        """使用Seaborn创建平行坐标图（使用线图模拟）"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 标准化数据到0-1范围
        normalized_data = (self.processed_data - self.processed_data.min()) / (self.processed_data.max() - self.processed_data.min())
        
        # 绘制每个样本的线
        for i in range(min(100, len(normalized_data))):  # 限制显示前100个样本
            ax.plot(range(len(normalized_data.columns)), normalized_data.iloc[i], alpha=0.3)
        
        ax.set_xticks(range(len(normalized_data.columns)))
        ax.set_xticklabels(normalized_data.columns, rotation=45)
        ax.set_ylabel('标准化值')
        ax.set_title('平行坐标图')
        ax.grid(True, alpha=0.3)
        
        filename = "parallel_coordinates_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_parallel_coordinates_plotly(self) -> str:
        """使用Plotly创建平行坐标图"""
        # 添加分类列
        plot_data = self.processed_data.copy()
        plot_data['cluster'] = pd.cut(plot_data.iloc[:, 0], bins=3, labels=[0, 1, 2])
        
        fig = go.Figure(data=
            go.Parcoords(
                line=dict(color=plot_data['cluster'],
                         colorscale='Viridis',
                         showscale=True),
                dimensions=list([
                    dict(range=[plot_data[col].min(), plot_data[col].max()],
                         label=col, values=plot_data[col])
                    for col in self.processed_data.columns
                ])
            )
        )
        
        fig.update_layout(
            title='平行坐标图',
            width=800,
            height=600
        )
        
        filename = "parallel_coordinates_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_parallel_coordinates_pyecharts(self) -> str:
        """使用Pyecharts创建平行坐标图"""
        from pyecharts.charts import Parallel
        from pyecharts import options as opts
        
        # 准备数据
        data = []
        for i in range(min(50, len(self.processed_data))):  # 限制数据量
            row = [float(self.processed_data.iloc[i, j]) for j in range(len(self.processed_data.columns))]
            data.append(row)
        
        # 创建维度配置
        schema = []
        for col in self.processed_data.columns:
            schema.append({
                "dim": len(schema),
                "name": col,
                "min": float(self.processed_data[col].min()),
                "max": float(self.processed_data[col].max())
            })
        
        parallel = (
            Parallel()
            .add_schema(schema)
            .add("数据", data)
            .set_global_opts(
                title_opts=opts.TitleOpts(title="平行坐标图"),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = "parallel_coordinates_pyecharts.html"
        filepath = self.output_dir / filename
        parallel.render(str(filepath))
        return str(filepath)
    
    def create_parallel_coordinates_bokeh(self) -> str:
        """使用Bokeh创建平行坐标图"""
        from bokeh.models import ColumnDataSource
        
        # 标准化数据
        normalized_data = (self.processed_data - self.processed_data.min()) / (self.processed_data.max() - self.processed_data.min())
        
        p = bk.figure(
            title="平行坐标图",
            x_axis_label="变量",
            y_axis_label="标准化值",
            width=800,
            height=600
        )
        
        # 设置x轴标签
        p.xaxis.ticker = list(range(len(normalized_data.columns)))
        p.xaxis.major_label_overrides = {i: col for i, col in enumerate(normalized_data.columns)}
        
        # 绘制每个样本的线
        for i in range(min(100, len(normalized_data))):
            y_values = [normalized_data.iloc[i, j] for j in range(len(normalized_data.columns))]
            p.line(range(len(normalized_data.columns)), y_values, alpha=0.3, line_width=1)
        
        filename = "parallel_coordinates_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p)
        return str(filepath)
    
    # ==================== 径向相关图 ====================
    def create_radial_correlation_matplotlib(self) -> str:
        """使用Matplotlib创建径向相关图"""
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # 获取变量对和相关系数
        pairs = self._get_variable_pairs()
        correlations = [abs(self.correlation_matrix.loc[pair[0], pair[1]]) for pair in pairs]
        
        # 计算角度
        angles = np.linspace(0, 2*np.pi, len(pairs), endpoint=False)
        
        # 绘制径向图
        bars = ax.bar(angles, correlations, width=0.3, alpha=0.7)
        
        # 设置标签
        labels = [f'{pair[0]}-{pair[1]}' for pair in pairs]
        ax.set_xticks(angles)
        ax.set_xticklabels(labels, rotation=45, ha='left')
        
        ax.set_ylim(0, 1)
        ax.set_title('径向相关图', pad=20)
        ax.grid(True)
        
        filename = "radial_correlation_matplotlib.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_radial_correlation_seaborn(self) -> str:
        """使用Seaborn创建径向相关图（使用极坐标）"""
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        pairs = self._get_variable_pairs()
        correlations = [abs(self.correlation_matrix.loc[pair[0], pair[1]]) for pair in pairs]
        angles = np.linspace(0, 2*np.pi, len(pairs), endpoint=False)
        
        # 使用seaborn颜色调色板
        colors = sns.color_palette("husl", len(pairs))
        
        bars = ax.bar(angles, correlations, width=0.3, alpha=0.7, color=colors)
        
        labels = [f'{pair[0]}-{pair[1]}' for pair in pairs]
        ax.set_xticks(angles)
        ax.set_xticklabels(labels, rotation=45, ha='left')
        
        ax.set_ylim(0, 1)
        ax.set_title('径向相关图', pad=20)
        
        filename = "radial_correlation_seaborn.png"
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        return str(filepath)
    
    def create_radial_correlation_plotly(self) -> str:
        """使用Plotly创建径向相关图"""
        pairs = self._get_variable_pairs()
        correlations = [abs(self.correlation_matrix.loc[pair[0], pair[1]]) for pair in pairs]
        labels = [f'{pair[0]}-{pair[1]}' for pair in pairs]
        
        fig = go.Figure(data=go.Scatterpolar(
            r=correlations,
            theta=labels,
            mode='markers+lines',
            fill='toself',
            name='相关强度'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=False,
            title='径向相关图',
            width=600,
            height=600
        )
        
        filename = "radial_correlation_plotly.html"
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        return str(filepath)
    
    def create_radial_correlation_pyecharts(self) -> str:
        """使用Pyecharts创建径向相关图"""
        from pyecharts.charts import Radar
        
        pairs = self._get_variable_pairs()
        correlations = [abs(self.correlation_matrix.loc[pair[0], pair[1]]) for pair in pairs]
        labels = [f'{pair[0]}-{pair[1]}' for pair in pairs]
        
        # 创建雷达图配置
        schema = [
            opts.RadarIndicatorItem(name=label, max_=1)
            for label in labels
        ]
        
        radar = (
            Radar()
            .add_schema(schema=schema)
            .add("相关强度", [correlations])
            .set_series_opts(label_opts=opts.LabelOpts(is_show=False))
            .set_global_opts(
                title_opts=opts.TitleOpts(title="径向相关图"),
                theme=ThemeType.MACARONS
            )
        )
        
        filename = "radial_correlation_pyecharts.html"
        filepath = self.output_dir / filename
        radar.render(str(filepath))
        return str(filepath)
    
    def create_radial_correlation_bokeh(self) -> str:
        """使用Bokeh创建径向相关图"""
        pairs = self._get_variable_pairs()
        correlations = [abs(self.correlation_matrix.loc[pair[0], pair[1]]) for pair in pairs]
        angles = np.linspace(0, 2*np.pi, len(pairs), endpoint=False)
        
        # 转换为笛卡尔坐标
        x = [r * np.cos(angle) for r, angle in zip(correlations, angles)]
        y = [r * np.sin(angle) for r, angle in zip(correlations, angles)]
        
        p = bk.figure(
            title="径向相关图",
            width=600,
            height=600,
            match_aspect=True
        )
        
        # 绘制径向线
        for i, (xi, yi) in enumerate(zip(x, y)):
            p.line([0, xi], [0, yi], line_width=2, alpha=0.7)
            p.circle([xi], [yi], size=10, alpha=0.8)
        
        # 添加圆形网格
        for r in [0.2, 0.4, 0.6, 0.8, 1.0]:
            circle_x = [r * np.cos(angle) for angle in np.linspace(0, 2*np.pi, 100)]
            circle_y = [r * np.sin(angle) for angle in np.linspace(0, 2*np.pi, 100)]
            p.line(circle_x, circle_y, line_color='gray', line_alpha=0.3)
        
        filename = "radial_correlation_bokeh.html"
        filepath = self.output_dir / filename
        bk.output_file(filepath)
        bk.save(p)
        return str(filepath)
    
    # ==================== 主要分析方法 ====================
    def run_analysis(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """运行相关性分析，返回按库分类的图表文件列表"""
        try:
            # 重新设置数据（如果传入了新数据）
            if df is not None:
                self.data = df
                self.processed_data = self._preprocess_data()
                self.correlation_matrix = self._calculate_correlation_matrix()
            
            # 生成所有图表
            self._generate_all_charts()
            
            total_charts = sum(len(charts) for charts in self.charts.values())
            print(f"[Correlation] Analysis complete. Generated {total_charts} charts total:")
            for lib, charts in self.charts.items():
                print(f"  - {lib}: {len(charts)} charts")
            
            return self.charts
            
        except Exception as e:
            print(f"[Correlation] Analysis failed: {str(e)}")
            return {"error": [f"相关性分析失败: {str(e)}"]}
    
    def analyze(self) -> Dict[str, Any]:
        """执行完整的相关性分析"""
        try:
            # 数据预处理
            self.processed_data = self._preprocess_data()
            
            # 计算相关矩阵
            self.correlation_matrix = self.processed_data.corr()
            
            # 生成所有图表
            chart_files = self._generate_all_charts()
            
            # 生成分析报告
            report = self._generate_analysis_report()
            
            return {
                "status": "success",
                "message": f"相关性分析完成，共生成 {len(chart_files)} 张图表",
                "chart_files": chart_files,
                "analysis_report": report,
                "correlation_matrix": self.correlation_matrix.to_dict(),
                "data_info": {
                    "shape": self.processed_data.shape,
                    "columns": list(self.processed_data.columns),
                    "missing_values": self.processed_data.isnull().sum().to_dict()
                }
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"相关性分析失败: {str(e)}",
                "chart_files": [],
                "analysis_report": None
            }
    
    def _generate_all_charts(self) -> List[str]:
        """生成所有图表"""
        chart_files = []
        
        # 图表生成器映射
        chart_generators = {
            # 散点图
            'scatter_plot': {
                'matplotlib': self.create_scatter_plot_matplotlib,
                'seaborn': self.create_scatter_plot_seaborn,
                'plotly': self.create_scatter_plot_plotly,
                'pyecharts': self.create_scatter_plot_pyecharts,
                'bokeh': self.create_scatter_plot_bokeh
            },
            # 热力图
            'heatmap': {
                'matplotlib': self.create_heatmap_matplotlib,
                'seaborn': self.create_heatmap_seaborn,
                'plotly': self.create_heatmap_plotly,
                'pyecharts': self.create_heatmap_pyecharts,
                'bokeh': self.create_heatmap_bokeh
            },
            # 气泡图
            'bubble_chart': {
                'matplotlib': self.create_bubble_chart_matplotlib,
                'seaborn': self.create_bubble_chart_seaborn,
                'plotly': self.create_bubble_chart_plotly,
                'pyecharts': self.create_bubble_chart_pyecharts,
                'bokeh': self.create_bubble_chart_bokeh
            },
            # 相关矩阵图
            'correlation_matrix': {
                'matplotlib': self.create_correlation_matrix_matplotlib,
                'seaborn': self.create_correlation_matrix_seaborn,
                'plotly': self.create_correlation_matrix_plotly,
                'pyecharts': self.create_correlation_matrix_pyecharts,
                'bokeh': self.create_correlation_matrix_bokeh
            },
            # 联合图
            'joint_plot': {
                'matplotlib': self.create_joint_plot_matplotlib,
                'seaborn': self.create_joint_plot_seaborn,
                'plotly': self.create_joint_plot_plotly,
                'pyecharts': self.create_joint_plot_pyecharts,
                'bokeh': self.create_joint_plot_bokeh
            },
            # 对角图
            'pair_plot': {
                'matplotlib': self.create_pair_plot_matplotlib,
                'seaborn': self.create_pair_plot_seaborn,
                'plotly': self.create_pair_plot_plotly,
                'pyecharts': self.create_pair_plot_pyecharts,
                'bokeh': self.create_pair_plot_bokeh
            },
            # 回归线图
            'regression_plot': {
                'matplotlib': self.create_regression_plot_matplotlib,
                'seaborn': self.create_regression_plot_seaborn,
                'plotly': self.create_regression_plot_plotly,
                'pyecharts': self.create_regression_plot_pyecharts,
                'bokeh': self.create_regression_plot_bokeh
            },
            # 相关网络图
            'correlation_network': {
                'matplotlib': self.create_correlation_network_matplotlib,
                'seaborn': self.create_correlation_network_seaborn,
                'plotly': self.create_correlation_network_plotly,
                'pyecharts': self.create_correlation_network_pyecharts,
                'bokeh': self.create_correlation_network_bokeh
            },
            # 平行坐标图
            'parallel_coordinates': {
                'matplotlib': self.create_parallel_coordinates_matplotlib,
                'seaborn': self.create_parallel_coordinates_seaborn,
                'plotly': self.create_parallel_coordinates_plotly,
                'pyecharts': self.create_parallel_coordinates_pyecharts,
                'bokeh': self.create_parallel_coordinates_bokeh
            },
            # 径向相关图
            'radial_correlation': {
                'matplotlib': self.create_radial_correlation_matplotlib,
                'seaborn': self.create_radial_correlation_seaborn,
                'plotly': self.create_radial_correlation_plotly,
                'pyecharts': self.create_radial_correlation_pyecharts,
                'bokeh': self.create_radial_correlation_bokeh
            }
        }
        
        # 生成所有图表
        for chart_type, generators in chart_generators.items():
            for library, generator_func in generators.items():
                try:
                    chart_file = generator_func()
                    chart_files.append(chart_file)
                    # 按库分类存储图表文件
                    if library in self.charts:
                        self.charts[library].append(chart_file)
                    print(f"✓ 生成 {chart_type} ({library}): {chart_file}")
                except Exception as e:
                    print(f"✗ 生成 {chart_type} ({library}) 失败: {str(e)}")
        
        return chart_files
    
    def _generate_analysis_report(self) -> Dict[str, Any]:
        """生成分析报告"""
        if self.correlation_matrix is None:
            return {}
        
        # 基本统计信息
        strong_correlations = []
        moderate_correlations = []
        weak_correlations = []
        
        pairs = self._get_variable_pairs()
        for pair in pairs:
            corr_val = self.correlation_matrix.loc[pair[0], pair[1]]
            abs_corr = abs(corr_val)
            
            if abs_corr >= 0.7:
                strong_correlations.append((pair[0], pair[1], corr_val))
            elif abs_corr >= 0.3:
                moderate_correlations.append((pair[0], pair[1], corr_val))
            else:
                weak_correlations.append((pair[0], pair[1], corr_val))
        
        # 多重共线性检查
        multicollinearity_pairs = [
            (pair[0], pair[1], corr_val) 
            for pair in pairs 
            for corr_val in [self.correlation_matrix.loc[pair[0], pair[1]]]
            if abs(corr_val) > 0.8
        ]
        
        report = {
            "summary": {
                "total_variables": len(self.correlation_matrix.columns),
                "total_pairs": len(pairs),
                "strong_correlations": len(strong_correlations),
                "moderate_correlations": len(moderate_correlations),
                "weak_correlations": len(weak_correlations),
                "multicollinearity_issues": len(multicollinearity_pairs)
            },
            "correlations": {
                "strong": strong_correlations[:10],  # 前10个强相关
                "moderate": moderate_correlations[:10],  # 前10个中等相关
                "multicollinearity": multicollinearity_pairs
            },
            "statistics": {
                "mean_correlation": float(self.correlation_matrix.values[np.triu_indices_from(self.correlation_matrix.values, k=1)].mean()),
                "max_correlation": float(self.correlation_matrix.values[np.triu_indices_from(self.correlation_matrix.values, k=1)].max()),
                "min_correlation": float(self.correlation_matrix.values[np.triu_indices_from(self.correlation_matrix.values, k=1)].min())
            }
        }
        
        return report