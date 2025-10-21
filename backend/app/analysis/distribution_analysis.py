"""
分布分析模块
专注于数据的统计特性、集中趋势和形状分析
支持10种图表类型，每种图表类型使用5个可视化库分别生成
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from pyecharts import options as opts
from pyecharts.charts import Bar, Line, Scatter
from pyecharts.globals import ThemeType
import bokeh.plotting as bk
from bokeh.models import HoverTool, ColumnDataSource
from bokeh.layouts import gridplot
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import warnings
from scipy import stats
import matplotlib.patches as mpatches
warnings.filterwarnings('ignore')

class DistributionAnalyzer:
    """分布分析器 - 支持10种图表类型，每种使用5个库生成"""
    
    # 定义10种图表类型
    CHART_TYPES = [
        'histogram',           # 直方图
        'kde',                # 核密度估计图
        'boxplot',            # 箱线图
        'violinplot',         # 小提琴图
        'cdf',                # 累积分布函数图
        'qqplot',             # Q-Q图
        'ecdf',               # 经验累积分布图
        'stemplot',           # 茎叶图
        'frequency_polygon',   # 频率多边形图
        'ogive'               # Ogive图（累积频率图）
    ]
    
    LIBRARIES = ['matplotlib', 'seaborn', 'plotly', 'pyecharts', 'bokeh']
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.charts = {lib: [] for lib in self.LIBRARIES}
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
        """数据预处理"""
        print("[Distribution] Starting data preprocessing...")
        
        # 1. 识别数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # 排除ID类列
        numeric_cols = [col for col in numeric_cols if 'id' not in col.lower()]
        
        print(f"[Distribution] Found {len(numeric_cols)} numeric columns: {numeric_cols}")
        print(f"[Distribution] Found {len(categorical_cols)} categorical columns: {categorical_cols}")
        
        # 2. 缺失值处理
        missing_ratio = df[numeric_cols].isnull().sum() / len(df)
        high_missing_cols = missing_ratio[missing_ratio > 0.1].index.tolist()
        
        if high_missing_cols:
            print(f"[Distribution] Removing columns with >10% missing values: {high_missing_cols}")
            numeric_cols = [col for col in numeric_cols if col not in high_missing_cols]
        
        # 对剩余列进行缺失值填充
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        
        # 3. 异常值处理（使用IQR方法）
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # 记录异常值数量
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            if len(outliers) > 0:
                print(f"[Distribution] Found {len(outliers)} outliers in {col}")
                # 将异常值替换为边界值
                df.loc[df[col] < lower_bound, col] = lower_bound
                df.loc[df[col] > upper_bound, col] = upper_bound
        
        return df, numeric_cols, categorical_cols
    
    # ==================== MATPLOTLIB 实现 ====================
    
    def matplotlib_histogram(self, data: pd.Series, col_name: str):
        """Matplotlib 直方图"""
        plt.figure(figsize=(10, 6))
        plt.hist(data, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title(f'Histogram - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_histogram_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_kde(self, data: pd.Series, col_name: str):
        """Matplotlib 核密度估计图"""
        plt.figure(figsize=(10, 6))
        data.plot.kde()
        plt.title(f'Kernel Density Estimation - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Density')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_kde_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_boxplot(self, data: pd.Series, col_name: str):
        """Matplotlib 箱线图"""
        plt.figure(figsize=(10, 6))
        plt.boxplot(data, vert=True)
        plt.title(f'Box Plot - {col_name}')
        plt.ylabel(col_name)
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_boxplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_violinplot(self, data: pd.Series, col_name: str):
        """Matplotlib 小提琴图"""
        plt.figure(figsize=(10, 6))
        plt.violinplot([data], positions=[1], showmeans=True, showmedians=True)
        plt.title(f'Violin Plot - {col_name}')
        plt.ylabel(col_name)
        plt.xticks([1], [col_name])
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_violinplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_cdf(self, data: pd.Series, col_name: str):
        """Matplotlib 累积分布函数图"""
        plt.figure(figsize=(10, 6))
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        plt.plot(sorted_data, y, marker='.', linestyle='-')
        plt.title(f'Cumulative Distribution Function - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Cumulative Probability')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_cdf_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_qqplot(self, data: pd.Series, col_name: str):
        """Matplotlib Q-Q图"""
        plt.figure(figsize=(10, 6))
        stats.probplot(data, dist="norm", plot=plt)
        plt.title(f'Q-Q Plot (Normal Distribution) - {col_name}')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_qqplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_ecdf(self, data: pd.Series, col_name: str):
        """Matplotlib 经验累积分布图"""
        plt.figure(figsize=(10, 6))
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        plt.step(sorted_data, y, where='post')
        plt.title(f'Empirical Cumulative Distribution Function - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Cumulative Probability')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_ecdf_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_stemplot(self, data: pd.Series, col_name: str):
        """Matplotlib 茎叶图（简化版）"""
        plt.figure(figsize=(10, 6))
        # 简化的茎叶图实现
        sorted_data = np.sort(data)
        stems = sorted_data.astype(int)
        leaves = ((sorted_data - stems) * 10).astype(int)
        
        # 绘制散点图模拟茎叶图
        plt.scatter(stems, leaves, alpha=0.6)
        plt.title(f'Stem-and-Leaf Plot - {col_name}')
        plt.xlabel('Stem')
        plt.ylabel('Leaf')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_stemplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_frequency_polygon(self, data: pd.Series, col_name: str):
        """Matplotlib 频率多边形图"""
        plt.figure(figsize=(10, 6))
        hist, bin_edges = np.histogram(data, bins=20)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        plt.plot(bin_centers, hist, marker='o', linestyle='-')
        plt.title(f'Frequency Polygon - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_frequency_polygon_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_ogive(self, data: pd.Series, col_name: str):
        """Matplotlib Ogive图（累积频率图）"""
        plt.figure(figsize=(10, 6))
        hist, bin_edges = np.histogram(data, bins=20)
        cumulative_freq = np.cumsum(hist)
        plt.plot(bin_edges[1:], cumulative_freq, marker='o', linestyle='-')
        plt.title(f'Ogive (Cumulative Frequency) - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Cumulative Frequency')
        plt.grid(True, alpha=0.3)
        
        filename = f'matplotlib_ogive_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    # ==================== SEABORN 实现 ====================
    
    def seaborn_histogram(self, data: pd.Series, col_name: str):
        """Seaborn 直方图"""
        plt.figure(figsize=(10, 6))
        sns.histplot(data, bins=30, kde=False)
        plt.title(f'Histogram - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Frequency')
        
        filename = f'seaborn_histogram_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_kde(self, data: pd.Series, col_name: str):
        """Seaborn 核密度估计图"""
        plt.figure(figsize=(10, 6))
        sns.kdeplot(data)
        plt.title(f'Kernel Density Estimation - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Density')
        
        filename = f'seaborn_kde_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_boxplot(self, data: pd.Series, col_name: str):
        """Seaborn 箱线图"""
        plt.figure(figsize=(10, 6))
        sns.boxplot(y=data)
        plt.title(f'Box Plot - {col_name}')
        plt.ylabel(col_name)
        
        filename = f'seaborn_boxplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_violinplot(self, data: pd.Series, col_name: str):
        """Seaborn 小提琴图"""
        plt.figure(figsize=(10, 6))
        sns.violinplot(y=data)
        plt.title(f'Violin Plot - {col_name}')
        plt.ylabel(col_name)
        
        filename = f'seaborn_violinplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_cdf(self, data: pd.Series, col_name: str):
        """Seaborn 累积分布函数图"""
        plt.figure(figsize=(10, 6))
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        sns.lineplot(x=sorted_data, y=y)
        plt.title(f'Cumulative Distribution Function - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Cumulative Probability')
        
        filename = f'seaborn_cdf_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_qqplot(self, data: pd.Series, col_name: str):
        """Seaborn Q-Q图"""
        plt.figure(figsize=(10, 6))
        stats.probplot(data, dist="norm", plot=plt)
        plt.title(f'Q-Q Plot (Normal Distribution) - {col_name}')
        
        filename = f'seaborn_qqplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_ecdf(self, data: pd.Series, col_name: str):
        """Seaborn 经验累积分布图"""
        plt.figure(figsize=(10, 6))
        sns.ecdfplot(data)
        plt.title(f'Empirical Cumulative Distribution Function - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Cumulative Probability')
        
        filename = f'seaborn_ecdf_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_stemplot(self, data: pd.Series, col_name: str):
        """Seaborn 茎叶图（简化版）"""
        plt.figure(figsize=(10, 6))
        sorted_data = np.sort(data)
        stems = sorted_data.astype(int)
        leaves = ((sorted_data - stems) * 10).astype(int)
        
        sns.scatterplot(x=stems, y=leaves)
        plt.title(f'Stem-and-Leaf Plot - {col_name}')
        plt.xlabel('Stem')
        plt.ylabel('Leaf')
        
        filename = f'seaborn_stemplot_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_frequency_polygon(self, data: pd.Series, col_name: str):
        """Seaborn 频率多边形图"""
        plt.figure(figsize=(10, 6))
        hist, bin_edges = np.histogram(data, bins=20)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        sns.lineplot(x=bin_centers, y=hist, marker='o')
        plt.title(f'Frequency Polygon - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Frequency')
        
        filename = f'seaborn_frequency_polygon_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_ogive(self, data: pd.Series, col_name: str):
        """Seaborn Ogive图（累积频率图）"""
        plt.figure(figsize=(10, 6))
        hist, bin_edges = np.histogram(data, bins=20)
        cumulative_freq = np.cumsum(hist)
        sns.lineplot(x=bin_edges[1:], y=cumulative_freq, marker='o')
        plt.title(f'Ogive (Cumulative Frequency) - {col_name}')
        plt.xlabel(col_name)
        plt.ylabel('Cumulative Frequency')
        
        filename = f'seaborn_ogive_{col_name}.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    # ==================== PLOTLY 实现 ====================
    
    def plotly_histogram(self, data: pd.Series, col_name: str):
        """Plotly 直方图"""
        fig = go.Figure(data=[go.Histogram(x=data, nbinsx=30)])
        fig.update_layout(
            title=f'Histogram - {col_name}',
            xaxis_title=col_name,
            yaxis_title='Frequency',
            width=800,
            height=600
        )
        
        filename = f'plotly_histogram_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_kde(self, data: pd.Series, col_name: str):
        """Plotly 核密度估计图"""
        fig = ff.create_distplot([data], [col_name], show_hist=False)
        fig.update_layout(
            title=f'Kernel Density Estimation - {col_name}',
            xaxis_title=col_name,
            yaxis_title='Density',
            width=800,
            height=600
        )
        
        filename = f'plotly_kde_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_boxplot(self, data: pd.Series, col_name: str):
        """Plotly 箱线图"""
        fig = go.Figure(data=[go.Box(y=data, name=col_name)])
        fig.update_layout(
            title=f'Box Plot - {col_name}',
            yaxis_title=col_name,
            width=800,
            height=600
        )
        
        filename = f'plotly_boxplot_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_violinplot(self, data: pd.Series, col_name: str):
        """Plotly 小提琴图"""
        fig = go.Figure(data=[go.Violin(y=data, name=col_name)])
        fig.update_layout(
            title=f'Violin Plot - {col_name}',
            yaxis_title=col_name,
            width=800,
            height=600
        )
        
        filename = f'plotly_violinplot_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_cdf(self, data: pd.Series, col_name: str):
        """Plotly 累积分布函数图"""
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        
        fig = go.Figure(data=[go.Scatter(x=sorted_data, y=y, mode='lines')])
        fig.update_layout(
            title=f'Cumulative Distribution Function - {col_name}',
            xaxis_title=col_name,
            yaxis_title='Cumulative Probability',
            width=800,
            height=600
        )
        
        filename = f'plotly_cdf_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_qqplot(self, data: pd.Series, col_name: str):
        """Plotly Q-Q图"""
        # 计算Q-Q图数据
        theoretical_quantiles, sample_quantiles = stats.probplot(data, dist="norm")[:2]
        
        fig = go.Figure(data=[go.Scatter(
            x=theoretical_quantiles[0], 
            y=theoretical_quantiles[1], 
            mode='markers',
            name='Q-Q Plot'
        )])
        
        # 添加参考线
        min_val = min(theoretical_quantiles[0].min(), theoretical_quantiles[1].min())
        max_val = max(theoretical_quantiles[0].max(), theoretical_quantiles[1].max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val], 
            y=[min_val, max_val], 
            mode='lines',
            name='Reference Line',
            line=dict(dash='dash')
        ))
        
        fig.update_layout(
            title=f'Q-Q Plot (Normal Distribution) - {col_name}',
            xaxis_title='Theoretical Quantiles',
            yaxis_title='Sample Quantiles',
            width=800,
            height=600
        )
        
        filename = f'plotly_qqplot_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_ecdf(self, data: pd.Series, col_name: str):
        """Plotly 经验累积分布图"""
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        
        fig = go.Figure(data=[go.Scatter(
            x=sorted_data, 
            y=y, 
            mode='lines',
            line=dict(shape='hv')  # 阶梯线
        )])
        fig.update_layout(
            title=f'Empirical Cumulative Distribution Function - {col_name}',
            xaxis_title=col_name,
            yaxis_title='Cumulative Probability',
            width=800,
            height=600
        )
        
        filename = f'plotly_ecdf_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_stemplot(self, data: pd.Series, col_name: str):
        """Plotly 茎叶图（简化版）"""
        sorted_data = np.sort(data)
        stems = sorted_data.astype(int)
        leaves = ((sorted_data - stems) * 10).astype(int)
        
        fig = go.Figure(data=[go.Scatter(
            x=stems, 
            y=leaves, 
            mode='markers',
            marker=dict(size=8)
        )])
        fig.update_layout(
            title=f'Stem-and-Leaf Plot - {col_name}',
            xaxis_title='Stem',
            yaxis_title='Leaf',
            width=800,
            height=600
        )
        
        filename = f'plotly_stemplot_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_frequency_polygon(self, data: pd.Series, col_name: str):
        """Plotly 频率多边形图"""
        hist, bin_edges = np.histogram(data, bins=20)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        fig = go.Figure(data=[go.Scatter(
            x=bin_centers, 
            y=hist, 
            mode='lines+markers'
        )])
        fig.update_layout(
            title=f'Frequency Polygon - {col_name}',
            xaxis_title=col_name,
            yaxis_title='Frequency',
            width=800,
            height=600
        )
        
        filename = f'plotly_frequency_polygon_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    def plotly_ogive(self, data: pd.Series, col_name: str):
        """Plotly Ogive图（累积频率图）"""
        hist, bin_edges = np.histogram(data, bins=20)
        cumulative_freq = np.cumsum(hist)
        
        fig = go.Figure(data=[go.Scatter(
            x=bin_edges[1:], 
            y=cumulative_freq, 
            mode='lines+markers'
        )])
        fig.update_layout(
            title=f'Ogive (Cumulative Frequency) - {col_name}',
            xaxis_title=col_name,
            yaxis_title='Cumulative Frequency',
            width=800,
            height=600
        )
        
        filename = f'plotly_ogive_{col_name}.html'
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        self.charts['plotly'].append(filename)
    
    # ==================== PYECHARTS 实现 ====================
    
    def pyecharts_histogram(self, data: pd.Series, col_name: str):
        """Pyecharts 直方图"""
        hist, bin_edges = np.histogram(data, bins=20)
        bin_centers = [f"{x:.2f}" for x in (bin_edges[:-1] + bin_edges[1:]) / 2]
        
        bar = (
            Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis(bin_centers)
            .add_yaxis("Frequency", hist.tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Histogram - {col_name}"),
                xaxis_opts=opts.AxisOpts(name=col_name),
                yaxis_opts=opts.AxisOpts(name="Frequency"),
            )
        )
        
        filename = f'pyecharts_histogram_{col_name}.html'
        filepath = self.output_dir / filename
        bar.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_kde(self, data: pd.Series, col_name: str):
        """Pyecharts 核密度估计图（简化为平滑曲线）"""
        # 计算KDE近似
        sorted_data = np.sort(data)
        x_vals = np.linspace(sorted_data.min(), sorted_data.max(), 50)
        kde_vals = []
        
        for x in x_vals:
            # 简单的高斯核密度估计
            distances = (sorted_data - x) ** 2
            weights = np.exp(-distances / (2 * data.std() ** 2))
            kde_vals.append(weights.mean())
        
        line = (
            Line(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([f"{x:.2f}" for x in x_vals])
            .add_yaxis("Density", kde_vals, is_smooth=True)
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Kernel Density Estimation - {col_name}"),
                xaxis_opts=opts.AxisOpts(name=col_name),
                yaxis_opts=opts.AxisOpts(name="Density"),
            )
        )
        
        filename = f'pyecharts_kde_{col_name}.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_boxplot(self, data: pd.Series, col_name: str):
        """Pyecharts 箱线图（使用散点图模拟）"""
        q1 = data.quantile(0.25)
        q2 = data.quantile(0.5)
        q3 = data.quantile(0.75)
        
        # 创建箱线图数据点
        box_data = [
            [0.8, q1], [1.2, q1],  # Q1线
            [0.8, q2], [1.2, q2],  # 中位数线
            [0.8, q3], [1.2, q3],  # Q3线
        ]
        
        scatter = (
            Scatter(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([str(x[0]) for x in box_data])
            .add_yaxis("Box Plot", [x[1] for x in box_data])
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Box Plot - {col_name}"),
                xaxis_opts=opts.AxisOpts(name="Position"),
                yaxis_opts=opts.AxisOpts(name=col_name),
            )
        )
        
        filename = f'pyecharts_boxplot_{col_name}.html'
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_violinplot(self, data: pd.Series, col_name: str):
        """Pyecharts 小提琴图（使用散点图模拟）"""
        # 简化为分布散点图
        scatter = (
            Scatter(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([1] * len(data))
            .add_yaxis("Violin Plot", data.tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Violin Plot - {col_name}"),
                xaxis_opts=opts.AxisOpts(name="Position"),
                yaxis_opts=opts.AxisOpts(name=col_name),
            )
        )
        
        filename = f'pyecharts_violinplot_{col_name}.html'
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_cdf(self, data: pd.Series, col_name: str):
        """Pyecharts 累积分布函数图"""
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        
        line = (
            Line(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([f"{x:.2f}" for x in sorted_data[::max(1, len(sorted_data)//50)]])
            .add_yaxis("CDF", y[::max(1, len(y)//50)].tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Cumulative Distribution Function - {col_name}"),
                xaxis_opts=opts.AxisOpts(name=col_name),
                yaxis_opts=opts.AxisOpts(name="Cumulative Probability"),
            )
        )
        
        filename = f'pyecharts_cdf_{col_name}.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_qqplot(self, data: pd.Series, col_name: str):
        """Pyecharts Q-Q图"""
        theoretical_quantiles, sample_quantiles = stats.probplot(data, dist="norm")[:2]
        
        scatter = (
            Scatter(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([f"{x:.2f}" for x in theoretical_quantiles[0]])
            .add_yaxis("Q-Q Plot", theoretical_quantiles[1].tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Q-Q Plot (Normal Distribution) - {col_name}"),
                xaxis_opts=opts.AxisOpts(name="Theoretical Quantiles"),
                yaxis_opts=opts.AxisOpts(name="Sample Quantiles"),
            )
        )
        
        filename = f'pyecharts_qqplot_{col_name}.html'
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_ecdf(self, data: pd.Series, col_name: str):
        """Pyecharts 经验累积分布图"""
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        
        line = (
            Line(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([f"{x:.2f}" for x in sorted_data[::max(1, len(sorted_data)//50)]])
            .add_yaxis("ECDF", y[::max(1, len(y)//50)].tolist(), is_step=True)
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Empirical Cumulative Distribution Function - {col_name}"),
                xaxis_opts=opts.AxisOpts(name=col_name),
                yaxis_opts=opts.AxisOpts(name="Cumulative Probability"),
            )
        )
        
        filename = f'pyecharts_ecdf_{col_name}.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_stemplot(self, data: pd.Series, col_name: str):
        """Pyecharts 茎叶图"""
        sorted_data = np.sort(data)
        stems = sorted_data.astype(int)
        leaves = ((sorted_data - stems) * 10).astype(int)
        
        scatter = (
            Scatter(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([str(x) for x in stems])
            .add_yaxis("Stem-Leaf", leaves.tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Stem-and-Leaf Plot - {col_name}"),
                xaxis_opts=opts.AxisOpts(name="Stem"),
                yaxis_opts=opts.AxisOpts(name="Leaf"),
            )
        )
        
        filename = f'pyecharts_stemplot_{col_name}.html'
        filepath = self.output_dir / filename
        scatter.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_frequency_polygon(self, data: pd.Series, col_name: str):
        """Pyecharts 频率多边形图"""
        hist, bin_edges = np.histogram(data, bins=20)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        line = (
            Line(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([f"{x:.2f}" for x in bin_centers])
            .add_yaxis("Frequency", hist.tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Frequency Polygon - {col_name}"),
                xaxis_opts=opts.AxisOpts(name=col_name),
                yaxis_opts=opts.AxisOpts(name="Frequency"),
            )
        )
        
        filename = f'pyecharts_frequency_polygon_{col_name}.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_ogive(self, data: pd.Series, col_name: str):
        """Pyecharts Ogive图"""
        hist, bin_edges = np.histogram(data, bins=20)
        cumulative_freq = np.cumsum(hist)
        
        line = (
            Line(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
            .add_xaxis([f"{x:.2f}" for x in bin_edges[1:]])
            .add_yaxis("Cumulative Frequency", cumulative_freq.tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Ogive (Cumulative Frequency) - {col_name}"),
                xaxis_opts=opts.AxisOpts(name=col_name),
                yaxis_opts=opts.AxisOpts(name="Cumulative Frequency"),
            )
        )
        
        filename = f'pyecharts_ogive_{col_name}.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    # ==================== BOKEH 实现 ====================
    
    def bokeh_histogram(self, data: pd.Series, col_name: str):
        """Bokeh 直方图"""
        hist, edges = np.histogram(data, bins=30)
        
        p = bk.figure(title=f"Histogram - {col_name}", width=800, height=600)
        p.quad(top=hist, bottom=0, left=edges[:-1], right=edges[1:], 
               fill_color="skyblue", line_color="white", alpha=0.7)
        p.xaxis.axis_label = col_name
        p.yaxis.axis_label = "Frequency"
        
        filename = f'bokeh_histogram_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_kde(self, data: pd.Series, col_name: str):
        """Bokeh 核密度估计图"""
        # 计算KDE近似
        sorted_data = np.sort(data)
        x_vals = np.linspace(sorted_data.min(), sorted_data.max(), 100)
        kde_vals = []
        
        for x in x_vals:
            distances = (sorted_data - x) ** 2
            weights = np.exp(-distances / (2 * data.std() ** 2))
            kde_vals.append(weights.mean())
        
        p = bk.figure(title=f"Kernel Density Estimation - {col_name}", width=800, height=600)
        p.line(x_vals, kde_vals, line_width=2, color='blue')
        p.xaxis.axis_label = col_name
        p.yaxis.axis_label = "Density"
        
        filename = f'bokeh_kde_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_boxplot(self, data: pd.Series, col_name: str):
        """Bokeh 箱线图"""
        q1 = data.quantile(0.25)
        q2 = data.quantile(0.5)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        upper = q3 + 1.5 * iqr
        lower = q1 - 1.5 * iqr
        
        p = bk.figure(title=f"Box Plot - {col_name}", width=800, height=600)
        
        # 箱体
        p.quad(top=q3, bottom=q1, left=0.8, right=1.2, 
               fill_color="lightblue", line_color="black", alpha=0.7)
        
        # 中位数线
        p.line([0.8, 1.2], [q2, q2], line_width=2, color="red")
        
        # 须线
        p.line([1, 1], [q3, upper], line_width=1, color="black")
        p.line([1, 1], [q1, lower], line_width=1, color="black")
        
        p.xaxis.axis_label = "Position"
        p.yaxis.axis_label = col_name
        
        filename = f'bokeh_boxplot_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_violinplot(self, data: pd.Series, col_name: str):
        """Bokeh 小提琴图（简化为散点图）"""
        p = bk.figure(title=f"Violin Plot - {col_name}", width=800, height=600)
        
        # 添加一些随机噪声来模拟小提琴图的宽度
        x_vals = np.random.normal(1, 0.1, len(data))
        p.circle(x_vals, data, size=6, alpha=0.6)
        
        p.xaxis.axis_label = "Position"
        p.yaxis.axis_label = col_name
        
        filename = f'bokeh_violinplot_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_cdf(self, data: pd.Series, col_name: str):
        """Bokeh 累积分布函数图"""
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        
        p = bk.figure(title=f"Cumulative Distribution Function - {col_name}", width=800, height=600)
        p.line(sorted_data, y, line_width=2, color='blue')
        p.xaxis.axis_label = col_name
        p.yaxis.axis_label = "Cumulative Probability"
        
        filename = f'bokeh_cdf_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_qqplot(self, data: pd.Series, col_name: str):
        """Bokeh Q-Q图"""
        theoretical_quantiles, sample_quantiles = stats.probplot(data, dist="norm")[:2]
        
        p = bk.figure(title=f"Q-Q Plot (Normal Distribution) - {col_name}", width=800, height=600)
        p.circle(theoretical_quantiles[0], theoretical_quantiles[1], size=6, alpha=0.6)
        
        # 添加参考线
        min_val = min(theoretical_quantiles[0].min(), theoretical_quantiles[1].min())
        max_val = max(theoretical_quantiles[0].max(), theoretical_quantiles[1].max())
        p.line([min_val, max_val], [min_val, max_val], line_width=2, color='red', line_dash='dashed')
        
        p.xaxis.axis_label = "Theoretical Quantiles"
        p.yaxis.axis_label = "Sample Quantiles"
        
        filename = f'bokeh_qqplot_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_ecdf(self, data: pd.Series, col_name: str):
        """Bokeh 经验累积分布图"""
        sorted_data = np.sort(data)
        y = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        
        p = bk.figure(title=f"Empirical Cumulative Distribution Function - {col_name}", width=800, height=600)
        p.step(sorted_data, y, line_width=2, color='blue', mode='after')
        p.xaxis.axis_label = col_name
        p.yaxis.axis_label = "Cumulative Probability"
        
        filename = f'bokeh_ecdf_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_stemplot(self, data: pd.Series, col_name: str):
        """Bokeh 茎叶图"""
        sorted_data = np.sort(data)
        stems = sorted_data.astype(int)
        leaves = ((sorted_data - stems) * 10).astype(int)
        
        p = bk.figure(title=f"Stem-and-Leaf Plot - {col_name}", width=800, height=600)
        p.circle(stems, leaves, size=8, alpha=0.6)
        p.xaxis.axis_label = "Stem"
        p.yaxis.axis_label = "Leaf"
        
        filename = f'bokeh_stemplot_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_frequency_polygon(self, data: pd.Series, col_name: str):
        """Bokeh 频率多边形图"""
        hist, bin_edges = np.histogram(data, bins=20)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        p = bk.figure(title=f"Frequency Polygon - {col_name}", width=800, height=600)
        p.line(bin_centers, hist, line_width=2, color='blue')
        p.circle(bin_centers, hist, size=6, color='blue')
        p.xaxis.axis_label = col_name
        p.yaxis.axis_label = "Frequency"
        
        filename = f'bokeh_frequency_polygon_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_ogive(self, data: pd.Series, col_name: str):
        """Bokeh Ogive图"""
        hist, bin_edges = np.histogram(data, bins=20)
        cumulative_freq = np.cumsum(hist)
        
        p = bk.figure(title=f"Ogive (Cumulative Frequency) - {col_name}", width=800, height=600)
        p.line(bin_edges[1:], cumulative_freq, line_width=2, color='blue')
        p.circle(bin_edges[1:], cumulative_freq, size=6, color='blue')
        p.xaxis.axis_label = col_name
        p.yaxis.axis_label = "Cumulative Frequency"
        
        filename = f'bokeh_ogive_{col_name}.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    # ==================== 主要生成方法 ====================
    
    def generate_all_charts(self, df: pd.DataFrame, numeric_cols: List[str]):
        """为每个数值列生成所有类型的图表"""
        print(f"[Distribution] Generating {len(self.CHART_TYPES)} chart types for {len(numeric_cols)} columns using {len(self.LIBRARIES)} libraries...")
        
        # 限制列数以避免生成过多图表
        cols_to_process = numeric_cols[:3]  # 最多处理3列
        
        for col in cols_to_process:
            print(f"[Distribution] Processing column: {col}")
            data = df[col]
            
            # 为每种图表类型生成5个库的版本
            for chart_type in self.CHART_TYPES:
                try:
                    # Matplotlib
                    method_name = f'matplotlib_{chart_type}'
                    if hasattr(self, method_name):
                        getattr(self, method_name)(data, col)
                    
                    # Seaborn
                    method_name = f'seaborn_{chart_type}'
                    if hasattr(self, method_name):
                        getattr(self, method_name)(data, col)
                    
                    # Plotly
                    method_name = f'plotly_{chart_type}'
                    if hasattr(self, method_name):
                        getattr(self, method_name)(data, col)
                    
                    # Pyecharts
                    method_name = f'pyecharts_{chart_type}'
                    if hasattr(self, method_name):
                        getattr(self, method_name)(data, col)
                    
                    # Bokeh
                    method_name = f'bokeh_{chart_type}'
                    if hasattr(self, method_name):
                        getattr(self, method_name)(data, col)
                        
                except Exception as e:
                    print(f"[Distribution] Error generating {chart_type} for {col}: {e}")
    
    def run_analysis(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """运行完整的分布分析"""
        print("[Distribution] Starting comprehensive distribution analysis...")
        
        # 数据预处理
        df_processed, numeric_cols, categorical_cols = self.preprocess_data(df)
        
        if not numeric_cols:
            print("[Distribution] No suitable numeric columns found for analysis.")
            return self.charts
        
        # 生成所有图表
        self.generate_all_charts(df_processed, numeric_cols)
        
        total_charts = sum(len(charts) for charts in self.charts.values())
        print(f"[Distribution] Analysis complete. Generated {total_charts} charts total:")
        for lib, charts in self.charts.items():
            print(f"  - {lib}: {len(charts)} charts")
        
        return self.charts