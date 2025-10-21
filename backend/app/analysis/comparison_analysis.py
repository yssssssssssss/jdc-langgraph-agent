"""
比较分析模块
比较组间差异，适用于A/B测试和分组评估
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
from pyecharts.charts import Bar, Radar, Funnel, Scatter, HeatMap
from pyecharts.globals import ThemeType
import bokeh.plotting as bk
from bokeh.models import HoverTool, ColumnDataSource, ColorBar, FactorRange
from bokeh.layouts import gridplot
from bokeh.transform import factor_cmap
from bokeh.palettes import Category20, Viridis256
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any
import warnings
from scipy import stats
from sklearn.preprocessing import StandardScaler
import itertools
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class ComparisonAnalyzer:
    """比较分析器 - 支持10种图表类型，每种使用5个库生成"""
    
    # 定义10种比较分析图表类型
    CHART_TYPES = [
        'bar_chart',              # 柱状图
        'grouped_bar_chart',      # 分组柱状图
        'stacked_bar_chart',      # 堆叠柱状图
        'error_bar_plot',         # 误差棒图
        'dot_plot',               # 点图
        'radar_chart',            # 雷达图
        'waterfall_chart',        # 瀑布图
        'heatmap_dendrogram',     # 热图树状图
        'bullet_chart',           # 子弹图
        'quadrant_chart'          # 四象限图
    ]
    
    LIBRARIES = ['matplotlib', 'seaborn', 'plotly', 'pyecharts', 'bokeh']

    def __init__(self, data: pd.DataFrame, output_dir: str):
        """
        初始化比较分析器
        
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
        self.numeric_columns = []
        self.categorical_columns = []
        self.group_stats = None

    def preprocess_data(self):
        """数据预处理 - 公有方法"""
        self.processed_data = self._preprocess_data()
        # 计算分组统计
        self._calculate_group_statistics()

    def _preprocess_data(self) -> pd.DataFrame:
        """数据预处理"""
        df = self.data.copy()
        
        # 识别数值列和分类列
        self.numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # 处理缺失值
        for col in self.numeric_columns:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mean(), inplace=True)
        
        for col in self.categorical_columns:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
        
        # 限制分类变量的类别数量
        for col in self.categorical_columns:
            if df[col].nunique() > 20:
                top_categories = df[col].value_counts().head(19).index.tolist()
                df[col] = df[col].apply(lambda x: x if x in top_categories else 'Others')
        
        return df

    def _calculate_group_statistics(self):
        """计算分组统计信息"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        group_stats = {}
        primary_cat = self.categorical_columns[0]  # 使用第一个分类变量作为主要分组变量
        
        for num_col in self.numeric_columns:
            stats_data = self.processed_data.groupby(primary_cat)[num_col].agg([
                'mean', 'std', 'count', 'min', 'max', 'median'
            ]).reset_index()
            group_stats[num_col] = stats_data
        
        self.group_stats = group_stats
        return group_stats

    def _get_relative_filename(self, filename: Path) -> str:
        """获取相对于输出目录的文件名"""
        return filename.name

    # ==================== 柱状图 (Bar Chart) ====================
    def create_bar_chart_matplotlib(self) -> str:
        """使用matplotlib创建柱状图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组均值
        grouped_data = self.processed_data.groupby(cat_col)[num_col].mean().sort_values(ascending=False)
        
        bars = ax.bar(range(len(grouped_data)), grouped_data.values, 
                     color=plt.cm.Set3(np.linspace(0, 1, len(grouped_data))))
        
        ax.set_xlabel(cat_col, fontsize=12)
        ax.set_ylabel(f'{num_col} (平均值)', fontsize=12)
        ax.set_title(f'{cat_col} vs {num_col} - 柱状图比较', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(grouped_data)))
        ax.set_xticklabels(grouped_data.index, rotation=45, ha='right')
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                   f'{height:.1f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        filename = self.output_dir / "bar_chart_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_bar_chart_seaborn(self) -> str:
        """使用seaborn创建柱状图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        plt.figure(figsize=(12, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 使用seaborn的barplot
        ax = sns.barplot(data=self.processed_data, x=cat_col, y=num_col, 
                        palette='Set2', ci=95, capsize=0.1)
        
        plt.title(f'{cat_col} vs {num_col} - 柱状图比较 (含95%置信区间)', 
                 fontsize=14, fontweight='bold')
        plt.xlabel(cat_col, fontsize=12)
        plt.ylabel(f'{num_col} (平均值)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
        # 添加数值标签
        for i, patch in enumerate(ax.patches):
            height = patch.get_height()
            if not np.isnan(height):
                ax.text(patch.get_x() + patch.get_width()/2., height + height*0.01,
                       f'{height:.1f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        filename = self.output_dir / "bar_chart_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_bar_chart_plotly(self) -> str:
        """使用plotly创建柱状图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_data = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'std']).reset_index()
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=grouped_data[cat_col],
            y=grouped_data['mean'],
            error_y=dict(type='data', array=grouped_data['std']),
            marker_color=px.colors.qualitative.Set3,
            text=[f'{val:.1f}' for val in grouped_data['mean']],
            textposition='outside',
            name=f'{num_col} 平均值'
        ))
        
        fig.update_layout(
            title=f'{cat_col} vs {num_col} - 柱状图比较',
            xaxis_title=cat_col,
            yaxis_title=f'{num_col} (平均值)',
            showlegend=False,
            template='plotly_white',
            font=dict(size=12),
            height=600
        )
        
        filename = self.output_dir / "bar_chart_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_bar_chart_pyecharts(self) -> str:
        """使用pyecharts创建柱状图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组均值
        grouped_data = self.processed_data.groupby(cat_col)[num_col].mean().sort_values(ascending=False)
        
        bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1200px", height="600px"))
        bar.add_xaxis(grouped_data.index.tolist())
        bar.add_yaxis(
            f"{num_col} 平均值",
            [round(val, 2) for val in grouped_data.values],
            label_opts=opts.LabelOpts(is_show=True, position="top")
        )
        bar.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{cat_col} vs {num_col} - 柱状图比较"),
            xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=45)),
            yaxis_opts=opts.AxisOpts(name=f"{num_col} (平均值)"),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "bar_chart_pyecharts.html"
        bar.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_bar_chart_bokeh(self) -> str:
        """使用bokeh创建柱状图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_data = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'std']).reset_index()
        
        source = ColumnDataSource(grouped_data)
        
        p = bk.figure(x_range=grouped_data[cat_col].tolist(), 
                     title=f"{cat_col} vs {num_col} - 柱状图比较",
                     width=800, height=600,
                     toolbar_location="above")
        
        p.vbar(x=cat_col, top='mean', width=0.8, source=source,
               color=factor_cmap(cat_col, palette=Category20[20], factors=grouped_data[cat_col].tolist()))
        
        # 添加误差棒
        p.segment(x0=cat_col, y0='mean', x1=cat_col, 
                 y1=grouped_data['mean'] + grouped_data['std'], 
                 source=source, line_width=2, color='black')
        p.segment(x0=cat_col, y0='mean', x1=cat_col, 
                 y1=grouped_data['mean'] - grouped_data['std'], 
                 source=source, line_width=2, color='black')
        
        p.xaxis.major_label_orientation = 45
        p.xgrid.grid_line_color = None
        p.add_tools(HoverTool(tooltips=[(cat_col, f"@{cat_col}"), 
                                       ("平均值", "@mean{0.00}"), 
                                       ("标准差", "@std{0.00}")]))
        
        filename = self.output_dir / "bar_chart_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 热图树状图 (Heatmap Dendrogram) ====================
    def create_heatmap_dendrogram_matplotlib(self) -> str:
        """使用matplotlib创建热图树状图"""
        if len(self.numeric_columns) < 3:
            return None
        
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import pdist
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 选择数值列进行聚类分析
        num_cols = self.numeric_columns[:8]  # 最多使用8个数值列
        cluster_data = self.processed_data[num_cols].fillna(0)
        
        # 计算相关性矩阵
        corr_matrix = cluster_data.corr()
        
        # 绘制热图
        im = ax1.imshow(corr_matrix, cmap='RdYlBu_r', aspect='auto')
        ax1.set_xticks(range(len(corr_matrix.columns)))
        ax1.set_yticks(range(len(corr_matrix.columns)))
        ax1.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
        ax1.set_yticklabels(corr_matrix.columns)
        ax1.set_title('相关性热图', fontsize=14, fontweight='bold')
        
        # 添加数值标签
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.columns)):
                text = ax1.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                               ha="center", va="center", color="black", fontsize=8)
        
        # 添加颜色条
        plt.colorbar(im, ax=ax1)
        
        # 绘制树状图
        if len(cluster_data) > 1:
            linkage_matrix = linkage(pdist(cluster_data.T), method='ward')
            dendrogram(linkage_matrix, labels=num_cols, ax=ax2, orientation='top')
            ax2.set_title('层次聚类树状图', fontsize=14, fontweight='bold')
            ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        filename = self.output_dir / "heatmap_dendrogram_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_heatmap_dendrogram_seaborn(self) -> str:
        """使用seaborn创建热图树状图"""
        if len(self.numeric_columns) < 3:
            return None
        
        # 选择数值列进行聚类分析
        num_cols = self.numeric_columns[:8]  # 最多使用8个数值列
        cluster_data = self.processed_data[num_cols].fillna(0)
        
        # 计算相关性矩阵
        corr_matrix = cluster_data.corr()
        
        # 使用seaborn的clustermap
        g = sns.clustermap(corr_matrix, annot=True, cmap='RdYlBu_r', 
                          center=0, square=True, linewidths=0.5,
                          cbar_kws={"shrink": .5}, figsize=(10, 8))
        
        g.fig.suptitle('相关性热图树状图', fontsize=14, fontweight='bold')
        
        filename = self.output_dir / "heatmap_dendrogram_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_heatmap_dendrogram_plotly(self) -> str:
        """使用plotly创建热图树状图"""
        if len(self.numeric_columns) < 3:
            return None
        
        # 选择数值列进行聚类分析
        num_cols = self.numeric_columns[:8]  # 最多使用8个数值列
        cluster_data = self.processed_data[num_cols].fillna(0)
        
        # 计算相关性矩阵
        corr_matrix = cluster_data.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdYlBu_r',
            text=corr_matrix.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title='相关性热图',
            xaxis_title='变量',
            yaxis_title='变量',
            template='plotly_white',
            font=dict(size=12),
            height=600,
            width=600
        )
        
        filename = self.output_dir / "heatmap_dendrogram_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_heatmap_dendrogram_pyecharts(self) -> str:
        """使用pyecharts创建热图树状图"""
        if len(self.numeric_columns) < 3:
            return None
        
        # 选择数值列进行聚类分析
        num_cols = self.numeric_columns[:8]  # 最多使用8个数值列
        cluster_data = self.processed_data[num_cols].fillna(0)
        
        # 计算相关性矩阵
        corr_matrix = cluster_data.corr()
        
        # 准备热图数据
        heatmap_data = []
        for i, row_name in enumerate(corr_matrix.index):
            for j, col_name in enumerate(corr_matrix.columns):
                heatmap_data.append([i, j, round(corr_matrix.iloc[i, j], 2)])
        
        heatmap = HeatMap(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
        heatmap.add_xaxis(corr_matrix.columns.tolist())
        heatmap.add_yaxis(
            "相关性",
            corr_matrix.index.tolist(),
            heatmap_data,
            label_opts=opts.LabelOpts(is_show=True, position="inside")
        )
        
        heatmap.set_global_opts(
            title_opts=opts.TitleOpts(title="相关性热图"),
            visualmap_opts=opts.VisualMapOpts(
                min_=-1, max_=1, is_calculable=True, orient="horizontal", pos_left="center"
            )
        )
        
        filename = self.output_dir / "heatmap_dendrogram_pyecharts.html"
        heatmap.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_heatmap_dendrogram_bokeh(self) -> str:
        """使用bokeh创建热图树状图"""
        if len(self.numeric_columns) < 3:
            return None
        
        # 选择数值列进行聚类分析
        num_cols = self.numeric_columns[:8]  # 最多使用8个数值列
        cluster_data = self.processed_data[num_cols].fillna(0)
        
        # 计算相关性矩阵
        corr_matrix = cluster_data.corr()
        
        # 准备数据
        x_vars = []
        y_vars = []
        correlations = []
        
        for i, row_name in enumerate(corr_matrix.index):
            for j, col_name in enumerate(corr_matrix.columns):
                x_vars.append(col_name)
                y_vars.append(row_name)
                correlations.append(corr_matrix.iloc[i, j])
        
        source = ColumnDataSource(data=dict(
            x_vars=x_vars,
            y_vars=y_vars,
            correlations=correlations
        ))
        
        p = bk.figure(title="相关性热图",
                     x_range=corr_matrix.columns.tolist(),
                     y_range=list(reversed(corr_matrix.index.tolist())),
                     width=600, height=600,
                     toolbar_location="above")
        
        p.rect(x='x_vars', y='y_vars', width=1, height=1, source=source,
               fill_color={'field': 'correlations', 'transform': ColorBar(palette=Viridis256, low=-1, high=1)})
        
        p.xaxis.major_label_orientation = 45
        
        filename = self.output_dir / "heatmap_dendrogram_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 子弹图 (Bullet Chart) ====================
    def create_bullet_chart_matplotlib(self) -> str:
        """使用matplotlib创建子弹图"""
        if not self.numeric_columns or not self.categorical_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_data = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'max']).reset_index()
        
        # 设置目标值（使用最大值的80%作为目标）
        target_values = grouped_data['max'] * 0.8
        
        y_pos = range(len(grouped_data))
        
        # 绘制背景条（目标范围）
        ax.barh(y_pos, grouped_data['max'], height=0.6, color='lightgray', alpha=0.5, label='最大值')
        
        # 绘制目标线
        ax.barh(y_pos, target_values, height=0.3, color='orange', alpha=0.7, label='目标值')
        
        # 绘制实际值
        ax.barh(y_pos, grouped_data['mean'], height=0.2, color='steelblue', label='实际值')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(grouped_data[cat_col])
        ax.set_xlabel(f'{num_col} 数值', fontsize=12)
        ax.set_ylabel(cat_col, fontsize=12)
        ax.set_title(f'{cat_col} vs {num_col} - 子弹图 (目标比较)', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        filename = self.output_dir / "bullet_chart_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_bullet_chart_seaborn(self) -> str:
        """使用seaborn创建子弹图（通过matplotlib实现）"""
        if not self.numeric_columns or not self.categorical_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_data = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'max']).reset_index()
        
        # 设置目标值（使用最大值的80%作为目标）
        target_values = grouped_data['max'] * 0.8
        
        y_pos = range(len(grouped_data))
        
        # 使用seaborn颜色调色板
        colors = sns.color_palette("Set2", 3)
        
        # 绘制背景条（目标范围）
        ax.barh(y_pos, grouped_data['max'], height=0.6, color=colors[0], alpha=0.5, label='最大值')
        
        # 绘制目标线
        ax.barh(y_pos, target_values, height=0.3, color=colors[1], alpha=0.7, label='目标值')
        
        # 绘制实际值
        ax.barh(y_pos, grouped_data['mean'], height=0.2, color=colors[2], label='实际值')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(grouped_data[cat_col])
        ax.set_xlabel(f'{num_col} 数值', fontsize=12)
        ax.set_ylabel(cat_col, fontsize=12)
        ax.set_title(f'{cat_col} vs {num_col} - 子弹图 (目标比较)', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        filename = self.output_dir / "bullet_chart_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_bullet_chart_plotly(self) -> str:
        """使用plotly创建子弹图"""
        if not self.numeric_columns or not self.categorical_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_data = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'max']).reset_index()
        
        # 设置目标值（使用最大值的80%作为目标）
        target_values = grouped_data['max'] * 0.8
        
        fig = go.Figure()
        
        # 添加背景条（最大值范围）
        fig.add_trace(go.Bar(
            y=grouped_data[cat_col],
            x=grouped_data['max'],
            orientation='h',
            marker_color='lightgray',
            opacity=0.5,
            name='最大值范围'
        ))
        
        # 添加目标值
        fig.add_trace(go.Bar(
            y=grouped_data[cat_col],
            x=target_values,
            orientation='h',
            marker_color='orange',
            opacity=0.7,
            name='目标值'
        ))
        
        # 添加实际值
        fig.add_trace(go.Bar(
            y=grouped_data[cat_col],
            x=grouped_data['mean'],
            orientation='h',
            marker_color='steelblue',
            name='实际值'
        ))
        
        fig.update_layout(
            title=f'{cat_col} vs {num_col} - 子弹图 (目标比较)',
            xaxis_title=f'{num_col} 数值',
            yaxis_title=cat_col,
            barmode='overlay',
            template='plotly_white',
            font=dict(size=12),
            height=600
        )
        
        filename = self.output_dir / "bullet_chart_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_bullet_chart_pyecharts(self) -> str:
        """使用pyecharts创建子弹图（使用条形图模拟）"""
        if not self.numeric_columns or not self.categorical_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_data = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'max']).reset_index()
        
        # 设置目标值（使用最大值的80%作为目标）
        target_values = grouped_data['max'] * 0.8
        
        bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1200px", height="600px"))
        bar.add_xaxis(grouped_data[cat_col].tolist())
        
        bar.add_yaxis(
            "最大值",
            [round(val, 2) for val in grouped_data['max']],
            label_opts=opts.LabelOpts(is_show=False)
        )
        
        bar.add_yaxis(
            "目标值",
            [round(val, 2) for val in target_values],
            label_opts=opts.LabelOpts(is_show=False)
        )
        
        bar.add_yaxis(
            "实际值",
            [round(val, 2) for val in grouped_data['mean']],
            label_opts=opts.LabelOpts(is_show=True, position="top")
        )
        
        bar.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{cat_col} vs {num_col} - 子弹图 (目标比较)"),
            xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=45)),
            yaxis_opts=opts.AxisOpts(name=f"{num_col} 数值"),
            legend_opts=opts.LegendOpts(pos_top="5%"),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "bullet_chart_pyecharts.html"
        bar.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_bullet_chart_bokeh(self) -> str:
        """使用bokeh创建子弹图"""
        if not self.numeric_columns or not self.categorical_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_data = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'max']).reset_index()
        
        # 设置目标值（使用最大值的80%作为目标）
        target_values = grouped_data['max'] * 0.8
        
        categories = grouped_data[cat_col].tolist()
        
        source = ColumnDataSource(data=dict(
            categories=categories,
            actual=grouped_data['mean'],
            target=target_values,
            maximum=grouped_data['max']
        ))
        
        p = bk.figure(y_range=categories,
                     title=f"{cat_col} vs {num_col} - 子弹图 (目标比较)",
                     width=800, height=600,
                     toolbar_location="above")
        
        # 绘制背景条（最大值）
        p.hbar(y='categories', right='maximum', height=0.6, 
               source=source, color='lightgray', alpha=0.5, legend_label='最大值')
        
        # 绘制目标值
        p.hbar(y='categories', right='target', height=0.3, 
               source=source, color='orange', alpha=0.7, legend_label='目标值')
        
        # 绘制实际值
        p.hbar(y='categories', right='actual', height=0.2, 
               source=source, color='steelblue', legend_label='实际值')
        
        p.legend.location = "bottom_right"
        p.add_tools(HoverTool(tooltips=[(cat_col, "@categories"), 
                                       ("实际值", "@actual{0.00}"), 
                                       ("目标值", "@target{0.00}"),
                                       ("最大值", "@maximum{0.00}")]))
        
        filename = self.output_dir / "bullet_chart_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 四象限图 (Quadrant Chart) ====================
    def create_quadrant_chart_matplotlib(self) -> str:
        """使用matplotlib创建四象限图"""
        if len(self.numeric_columns) < 2:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        x_col = self.numeric_columns[0]
        y_col = self.numeric_columns[1]
        
        # 计算中位数作为象限分割线
        x_median = self.processed_data[x_col].median()
        y_median = self.processed_data[y_col].median()
        
        # 根据分类列着色（如果有的话）
        if self.categorical_columns:
            cat_col = self.categorical_columns[0]
            categories = self.processed_data[cat_col].unique()
            colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
            
            for i, category in enumerate(categories):
                mask = self.processed_data[cat_col] == category
                ax.scatter(self.processed_data.loc[mask, x_col], 
                          self.processed_data.loc[mask, y_col],
                          c=[colors[i]], label=category, s=60, alpha=0.7)
        else:
            ax.scatter(self.processed_data[x_col], self.processed_data[y_col], 
                      s=60, alpha=0.7, color='steelblue')
        
        # 添加象限分割线
        ax.axhline(y=y_median, color='red', linestyle='--', alpha=0.7, linewidth=2)
        ax.axvline(x=x_median, color='red', linestyle='--', alpha=0.7, linewidth=2)
        
        # 添加象限标签
        ax.text(ax.get_xlim()[1]*0.9, ax.get_ylim()[1]*0.9, '高-高', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        ax.text(ax.get_xlim()[0]*0.9, ax.get_ylim()[1]*0.9, '低-高', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
        ax.text(ax.get_xlim()[0]*0.9, ax.get_ylim()[0]*0.9, '低-低', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7))
        ax.text(ax.get_xlim()[1]*0.9, ax.get_ylim()[0]*0.9, '高-低', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        
        ax.set_xlabel(x_col, fontsize=12)
        ax.set_ylabel(y_col, fontsize=12)
        ax.set_title(f'{x_col} vs {y_col} - 四象限图', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        if self.categorical_columns:
            ax.legend()
        
        plt.tight_layout()
        filename = self.output_dir / "quadrant_chart_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_quadrant_chart_seaborn(self) -> str:
        """使用seaborn创建四象限图"""
        if len(self.numeric_columns) < 2:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        x_col = self.numeric_columns[0]
        y_col = self.numeric_columns[1]
        
        # 计算中位数作为象限分割线
        x_median = self.processed_data[x_col].median()
        y_median = self.processed_data[y_col].median()
        
        # 使用seaborn绘制散点图
        if self.categorical_columns:
            cat_col = self.categorical_columns[0]
            sns.scatterplot(data=self.processed_data, x=x_col, y=y_col, 
                           hue=cat_col, s=80, alpha=0.7, ax=ax)
        else:
            sns.scatterplot(data=self.processed_data, x=x_col, y=y_col, 
                           s=80, alpha=0.7, ax=ax)
        
        # 添加象限分割线
        ax.axhline(y=y_median, color='red', linestyle='--', alpha=0.7, linewidth=2)
        ax.axvline(x=x_median, color='red', linestyle='--', alpha=0.7, linewidth=2)
        
        # 添加象限标签
        ax.text(ax.get_xlim()[1]*0.9, ax.get_ylim()[1]*0.9, '高-高', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        ax.text(ax.get_xlim()[0]*0.9, ax.get_ylim()[1]*0.9, '低-高', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
        ax.text(ax.get_xlim()[0]*0.9, ax.get_ylim()[0]*0.9, '低-低', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral", alpha=0.7))
        ax.text(ax.get_xlim()[1]*0.9, ax.get_ylim()[0]*0.9, '高-低', 
               fontsize=12, fontweight='bold', ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        
        ax.set_title(f'{x_col} vs {y_col} - 四象限图', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = self.output_dir / "quadrant_chart_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_quadrant_chart_plotly(self) -> str:
        """使用plotly创建四象限图"""
        if len(self.numeric_columns) < 2:
            return None
        
        x_col = self.numeric_columns[0]
        y_col = self.numeric_columns[1]
        
        # 计算中位数作为象限分割线
        x_median = self.processed_data[x_col].median()
        y_median = self.processed_data[y_col].median()
        
        fig = go.Figure()
        
        # 根据分类列着色（如果有的话）
        if self.categorical_columns:
            cat_col = self.categorical_columns[0]
            categories = self.processed_data[cat_col].unique()
            
            for category in categories:
                mask = self.processed_data[cat_col] == category
                fig.add_trace(go.Scatter(
                    x=self.processed_data.loc[mask, x_col],
                    y=self.processed_data.loc[mask, y_col],
                    mode='markers',
                    name=str(category),
                    marker=dict(size=8, opacity=0.7)
                ))
        else:
            fig.add_trace(go.Scatter(
                x=self.processed_data[x_col],
                y=self.processed_data[y_col],
                mode='markers',
                name='数据点',
                marker=dict(size=8, opacity=0.7, color='steelblue')
            ))
        
        # 添加象限分割线
        fig.add_hline(y=y_median, line_dash="dash", line_color="red", opacity=0.7)
        fig.add_vline(x=x_median, line_dash="dash", line_color="red", opacity=0.7)
        
        # 添加象限标签
        x_range = self.processed_data[x_col].max() - self.processed_data[x_col].min()
        y_range = self.processed_data[y_col].max() - self.processed_data[y_col].min()
        
        fig.add_annotation(x=self.processed_data[x_col].max() - x_range*0.1, 
                          y=self.processed_data[y_col].max() - y_range*0.1,
                          text="高-高", showarrow=False, 
                          bgcolor="lightgreen", opacity=0.7)
        fig.add_annotation(x=self.processed_data[x_col].min() + x_range*0.1, 
                          y=self.processed_data[y_col].max() - y_range*0.1,
                          text="低-高", showarrow=False, 
                          bgcolor="lightyellow", opacity=0.7)
        fig.add_annotation(x=self.processed_data[x_col].min() + x_range*0.1, 
                          y=self.processed_data[y_col].min() + y_range*0.1,
                          text="低-低", showarrow=False, 
                          bgcolor="lightcoral", opacity=0.7)
        fig.add_annotation(x=self.processed_data[x_col].max() - x_range*0.1, 
                          y=self.processed_data[y_col].min() + y_range*0.1,
                          text="高-低", showarrow=False, 
                          bgcolor="lightblue", opacity=0.7)
        
        fig.update_layout(
            title=f'{x_col} vs {y_col} - 四象限图',
            xaxis_title=x_col,
            yaxis_title=y_col,
            template='plotly_white',
            font=dict(size=12),
            height=600,
            width=600
        )
        
        filename = self.output_dir / "quadrant_chart_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_quadrant_chart_pyecharts(self) -> str:
        """使用pyecharts创建四象限图"""
        if len(self.numeric_columns) < 2:
            return None
        
        x_col = self.numeric_columns[0]
        y_col = self.numeric_columns[1]
        
        # 计算中位数作为象限分割线
        x_median = self.processed_data[x_col].median()
        y_median = self.processed_data[y_col].median()
        
        scatter = Scatter(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
        
        # 根据分类列分组（如果有的话）
        if self.categorical_columns:
            cat_col = self.categorical_columns[0]
            categories = self.processed_data[cat_col].unique()
            
            for category in categories:
                mask = self.processed_data[cat_col] == category
                data_points = []
                for _, row in self.processed_data[mask].iterrows():
                    data_points.append([row[x_col], row[y_col]])
                
                scatter.add_xaxis([str(category)])
                scatter.add_yaxis(
                    str(category),
                    data_points,
                    symbol_size=8
                )
        else:
            data_points = []
            for _, row in self.processed_data.iterrows():
                data_points.append([row[x_col], row[y_col]])
            
            scatter.add_xaxis(["数据点"])
            scatter.add_yaxis(
                "数据点",
                data_points,
                symbol_size=8
            )
        
        scatter.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{x_col} vs {y_col} - 四象限图"),
            xaxis_opts=opts.AxisOpts(name=x_col, type_="value"),
            yaxis_opts=opts.AxisOpts(name=y_col, type_="value"),
            legend_opts=opts.LegendOpts(pos_top="5%"),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "quadrant_chart_pyecharts.html"
        scatter.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_quadrant_chart_bokeh(self) -> str:
        """使用bokeh创建四象限图"""
        if len(self.numeric_columns) < 2:
            return None
        
        x_col = self.numeric_columns[0]
        y_col = self.numeric_columns[1]
        
        # 计算中位数作为象限分割线
        x_median = self.processed_data[x_col].median()
        y_median = self.processed_data[y_col].median()
        
        p = bk.figure(title=f"{x_col} vs {y_col} - 四象限图",
                     width=600, height=600,
                     toolbar_location="above")
        
        # 根据分类列着色（如果有的话）
        if self.categorical_columns:
            cat_col = self.categorical_columns[0]
            categories = self.processed_data[cat_col].unique()
            colors = Category10[min(len(categories), 10)]
            
            for i, category in enumerate(categories):
                mask = self.processed_data[cat_col] == category
                p.circle(self.processed_data.loc[mask, x_col], 
                        self.processed_data.loc[mask, y_col],
                        size=8, alpha=0.7, color=colors[i % len(colors)], 
                        legend_label=str(category))
        else:
            p.circle(self.processed_data[x_col], self.processed_data[y_col],
                    size=8, alpha=0.7, color='steelblue')
        
        # 添加象限分割线
        p.line([x_median, x_median], [self.processed_data[y_col].min(), self.processed_data[y_col].max()],
               line_dash="dashed", line_color="red", line_alpha=0.7, line_width=2)
        p.line([self.processed_data[x_col].min(), self.processed_data[x_col].max()], [y_median, y_median],
               line_dash="dashed", line_color="red", line_alpha=0.7, line_width=2)
        
        p.xaxis.axis_label = x_col
        p.yaxis.axis_label = y_col
        
        if self.categorical_columns:
            p.legend.location = "top_left"
        
        p.add_tools(HoverTool(tooltips=[(x_col, f"@{x_col}"), (y_col, f"@{y_col}")]))
        
        filename = self.output_dir / "quadrant_chart_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 主要分析方法 ====================
    def analyze(self) -> Dict[str, List[str]]:
        """执行比较分析，返回与runner.py兼容的格式"""
        try:
            # 数据预处理
            self.preprocess_data()
            
            # 初始化图表文件列表，按库分类
            all_charts = {
                'matplotlib': [],
                'seaborn': [],
                'plotly': [],
                'pyecharts': [],
                'bokeh': []
            }
            
            # 生成所有图表类型
            chart_methods = {
                'bar_chart': [
                    ('matplotlib', self.create_bar_chart_matplotlib),
                    ('seaborn', self.create_bar_chart_seaborn),
                    ('plotly', self.create_bar_chart_plotly),
                    ('pyecharts', self.create_bar_chart_pyecharts),
                    ('bokeh', self.create_bar_chart_bokeh)
                ],
                'grouped_bar_chart': [
                    ('matplotlib', self.create_grouped_bar_chart_matplotlib),
                    ('seaborn', self.create_grouped_bar_chart_seaborn),
                    ('plotly', self.create_grouped_bar_chart_plotly),
                    ('pyecharts', self.create_grouped_bar_chart_pyecharts),
                    ('bokeh', self.create_grouped_bar_chart_bokeh)
                ],
                'stacked_bar_chart': [
                    ('matplotlib', self.create_stacked_bar_chart_matplotlib),
                    ('seaborn', self.create_stacked_bar_chart_seaborn),
                    ('plotly', self.create_stacked_bar_chart_plotly),
                    ('pyecharts', self.create_stacked_bar_chart_pyecharts),
                    ('bokeh', self.create_stacked_bar_chart_bokeh)
                ],
                'error_bar_plot': [
                    ('matplotlib', self.create_error_bar_plot_matplotlib),
                    ('seaborn', self.create_error_bar_plot_seaborn),
                    ('plotly', self.create_error_bar_plot_plotly),
                    ('pyecharts', self.create_error_bar_plot_pyecharts),
                    ('bokeh', self.create_error_bar_plot_bokeh)
                ],
                'dot_plot': [
                    ('matplotlib', self.create_dot_plot_matplotlib),
                    ('seaborn', self.create_dot_plot_seaborn),
                    ('plotly', self.create_dot_plot_plotly),
                    ('pyecharts', self.create_dot_plot_pyecharts),
                    ('bokeh', self.create_dot_plot_bokeh)
                ],
                'radar_chart': [
                    ('matplotlib', self.create_radar_chart_matplotlib),
                    ('seaborn', self.create_radar_chart_seaborn),
                    ('plotly', self.create_radar_chart_plotly),
                    ('pyecharts', self.create_radar_chart_pyecharts),
                    ('bokeh', self.create_radar_chart_bokeh)
                ],
                'waterfall_chart': [
                    ('matplotlib', self.create_waterfall_chart_matplotlib),
                    ('seaborn', self.create_waterfall_chart_seaborn),
                    ('plotly', self.create_waterfall_chart_plotly),
                    ('pyecharts', self.create_waterfall_chart_pyecharts),
                    ('bokeh', self.create_waterfall_chart_bokeh)
                ],
                'heatmap_dendrogram': [
                    ('matplotlib', self.create_heatmap_dendrogram_matplotlib),
                    ('seaborn', self.create_heatmap_dendrogram_seaborn),
                    ('plotly', self.create_heatmap_dendrogram_plotly),
                    ('pyecharts', self.create_heatmap_dendrogram_pyecharts),
                    ('bokeh', self.create_heatmap_dendrogram_bokeh)
                ],
                'bullet_chart': [
                    ('matplotlib', self.create_bullet_chart_matplotlib),
                    ('seaborn', self.create_bullet_chart_seaborn),
                    ('plotly', self.create_bullet_chart_plotly),
                    ('pyecharts', self.create_bullet_chart_pyecharts),
                    ('bokeh', self.create_bullet_chart_bokeh)
                ],
                'quadrant_chart': [
                    ('matplotlib', self.create_quadrant_chart_matplotlib),
                    ('seaborn', self.create_quadrant_chart_seaborn),
                    ('plotly', self.create_quadrant_chart_plotly),
                    ('pyecharts', self.create_quadrant_chart_pyecharts),
                    ('bokeh', self.create_quadrant_chart_bokeh)
                ]
            }
            
            # 执行图表生成
            for chart_type, methods in chart_methods.items():
                for library, method in methods:
                    try:
                        result = method()
                        if result:
                            # 将生成的文件路径添加到对应库的列表中
                            if isinstance(result, str):
                                all_charts[library].append(result)
                                self.charts[library].append(result)  # 同步到self.charts
                            elif isinstance(result, list):
                                all_charts[library].extend(result)
                                self.charts[library].extend(result)  # 同步到self.charts
                            print(f"成功生成 {chart_type} - {method.__name__}")
                    except Exception as e:
                        print(f"生成 {chart_type} - {method.__name__} 时出错: {str(e)}")
                        continue
            
            return all_charts
            
        except Exception as e:
            print(f"比较分析执行出错: {str(e)}")
            return {
                'matplotlib': [],
                'seaborn': [],
                'plotly': [],
                'pyecharts': [],
                'bokeh': []
            }

    def generate_analysis_report(self) -> str:
        """生成比较分析报告"""
        report = []
        report.append("# 比较分析报告\n")
        
        # 数据概览
        report.append("## 数据概览")
        report.append(f"- 总行数: {len(self.data)}")
        report.append(f"- 数值列: {len(self.numeric_columns)} 个")
        report.append(f"- 分类列: {len(self.categorical_columns)} 个")
        
        if self.numeric_columns:
            report.append(f"- 数值列名称: {', '.join(self.numeric_columns)}")
        if self.categorical_columns:
            report.append(f"- 分类列名称: {', '.join(self.categorical_columns)}")
        
        # 分组统计
        if self.categorical_columns and self.numeric_columns:
            report.append("\n## 分组统计分析")
            cat_col = self.categorical_columns[0]
            num_col = self.numeric_columns[0]
            
            grouped_stats = self.processed_data.groupby(cat_col)[num_col].agg(['count', 'mean', 'std', 'min', 'max'])
            
            report.append(f"### {cat_col} 分组的 {num_col} 统计:")
            for category, stats in grouped_stats.iterrows():
                report.append(f"- **{category}**: 均值={stats['mean']:.2f}, 标准差={stats['std']:.2f}, 样本数={stats['count']}")
        
        # 图表生成统计
        report.append("\n## 图表生成统计")
        total_charts = sum(len(charts) for charts in self.charts.values())
        report.append(f"- 总图表数: {total_charts}")
        
        for library, charts in self.charts.items():
            if charts:
                report.append(f"- {library}: {len(charts)} 个图表")
        
        # 分析建议
        report.append("\n## 分析建议")
        if len(self.categorical_columns) > 0 and len(self.numeric_columns) > 0:
            report.append("- 建议重点关注分组柱状图和误差棒图，了解不同组别间的差异")
            report.append("- 四象限图可以帮助识别数据的分布模式和异常值")
            if len(self.numeric_columns) >= 3:
                report.append("- 雷达图适合多维度比较分析")
                report.append("- 热图树状图可以揭示变量间的聚类关系")
        
        if len(self.categorical_columns) > 1:
            report.append("- 多个分类变量可以进行交叉比较分析")
        
        return "\n".join(report)

    # ==================== 分组柱状图 (Grouped Bar Chart) ====================
    def create_grouped_bar_chart_matplotlib(self) -> str:
        """使用matplotlib创建分组柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='mean'
        ).fillna(0)
        
        # 绘制分组柱状图
        pivot_data.plot(kind='bar', ax=ax, width=0.8, 
                       colormap='Set3', rot=45)
        
        ax.set_title(f'{cat_col1} vs {cat_col2} - {num_col} 分组柱状图', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel(cat_col1, fontsize=12)
        ax.set_ylabel(f'{num_col} (平均值)', fontsize=12)
        ax.legend(title=cat_col2, bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        filename = self.output_dir / "grouped_bar_chart_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_grouped_bar_chart_seaborn(self) -> str:
        """使用seaborn创建分组柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        plt.figure(figsize=(14, 8))
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 使用seaborn的catplot
        g = sns.catplot(data=self.processed_data, x=cat_col1, y=num_col, 
                       hue=cat_col2, kind='bar', palette='Set2',
                       height=8, aspect=1.5, ci=95)
        
        g.set_axis_labels(cat_col1, f'{num_col} (平均值)')
        g.fig.suptitle(f'{cat_col1} vs {cat_col2} - {num_col} 分组柱状图', 
                      fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        
        filename = self.output_dir / "grouped_bar_chart_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_grouped_bar_chart_plotly(self) -> str:
        """使用plotly创建分组柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='mean'
        ).fillna(0)
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        for i, col in enumerate(pivot_data.columns):
            fig.add_trace(go.Bar(
                name=str(col),
                x=pivot_data.index,
                y=pivot_data[col],
                marker_color=colors[i % len(colors)],
                text=[f'{val:.1f}' for val in pivot_data[col]],
                textposition='outside'
            ))
        
        fig.update_layout(
            title=f'{cat_col1} vs {cat_col2} - {num_col} 分组柱状图',
            xaxis_title=cat_col1,
            yaxis_title=f'{num_col} (平均值)',
            barmode='group',
            template='plotly_white',
            font=dict(size=12),
            height=600,
            legend=dict(title=cat_col2)
        )
        
        filename = self.output_dir / "grouped_bar_chart_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_grouped_bar_chart_pyecharts(self) -> str:
        """使用pyecharts创建分组柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='mean'
        ).fillna(0)
        
        bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1400px", height="600px"))
        bar.add_xaxis(pivot_data.index.tolist())
        
        for col in pivot_data.columns:
            bar.add_yaxis(
                str(col),
                [round(val, 2) for val in pivot_data[col]],
                label_opts=opts.LabelOpts(is_show=True, position="top")
            )
        
        bar.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{cat_col1} vs {cat_col2} - {num_col} 分组柱状图"),
            xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=45)),
            yaxis_opts=opts.AxisOpts(name=f"{num_col} (平均值)"),
            legend_opts=opts.LegendOpts(pos_top="5%"),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "grouped_bar_chart_pyecharts.html"
        bar.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_grouped_bar_chart_bokeh(self) -> str:
        """使用bokeh创建分组柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='mean'
        ).fillna(0)
        
        categories = pivot_data.index.tolist()
        subcategories = pivot_data.columns.tolist()
        
        # 创建多级分类
        x = [(cat, subcat) for cat in categories for subcat in subcategories]
        counts = []
        for cat in categories:
            for subcat in subcategories:
                counts.append(pivot_data.loc[cat, subcat])
        
        source = ColumnDataSource(data=dict(x=x, counts=counts))
        
        p = bk.figure(x_range=FactorRange(*x), 
                     title=f"{cat_col1} vs {cat_col2} - {num_col} 分组柱状图",
                     width=1000, height=600,
                     toolbar_location="above")
        
        p.vbar(x='x', top='counts', width=0.8, source=source,
               color=factor_cmap('x', palette=Category20[20], factors=x, start=1, end=2))
        
        p.y_range.start = 0
        p.x_range.range_padding = 0.1
        p.xaxis.major_label_orientation = 45
        p.xgrid.grid_line_color = None
        
        filename = self.output_dir / "grouped_bar_chart_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 堆叠柱状图 (Stacked Bar Chart) ====================
    def create_stacked_bar_chart_matplotlib(self) -> str:
        """使用matplotlib创建堆叠柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='sum'
        ).fillna(0)
        
        # 绘制堆叠柱状图
        pivot_data.plot(kind='bar', stacked=True, ax=ax, 
                       colormap='Set3', rot=45)
        
        ax.set_title(f'{cat_col1} vs {cat_col2} - {num_col} 堆叠柱状图', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel(cat_col1, fontsize=12)
        ax.set_ylabel(f'{num_col} (总和)', fontsize=12)
        ax.legend(title=cat_col2, bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        filename = self.output_dir / "stacked_bar_chart_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_stacked_bar_chart_seaborn(self) -> str:
        """使用seaborn创建堆叠柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='sum'
        ).fillna(0)
        
        # 使用matplotlib绘制堆叠柱状图（seaborn没有直接的堆叠柱状图）
        pivot_data.plot(kind='bar', stacked=True, ax=ax, 
                       color=sns.color_palette("Set2", len(pivot_data.columns)))
        
        ax.set_title(f'{cat_col1} vs {cat_col2} - {num_col} 堆叠柱状图', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel(cat_col1, fontsize=12)
        ax.set_ylabel(f'{num_col} (总和)', fontsize=12)
        ax.legend(title=cat_col2, bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        filename = self.output_dir / "stacked_bar_chart_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_stacked_bar_chart_plotly(self) -> str:
        """使用plotly创建堆叠柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='sum'
        ).fillna(0)
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        for i, col in enumerate(pivot_data.columns):
            fig.add_trace(go.Bar(
                name=str(col),
                x=pivot_data.index,
                y=pivot_data[col],
                marker_color=colors[i % len(colors)]
            ))
        
        fig.update_layout(
            title=f'{cat_col1} vs {cat_col2} - {num_col} 堆叠柱状图',
            xaxis_title=cat_col1,
            yaxis_title=f'{num_col} (总和)',
            barmode='stack',
            template='plotly_white',
            font=dict(size=12),
            height=600,
            legend=dict(title=cat_col2)
        )
        
        filename = self.output_dir / "stacked_bar_chart_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_stacked_bar_chart_pyecharts(self) -> str:
        """使用pyecharts创建堆叠柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='sum'
        ).fillna(0)
        
        bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1200px", height="600px"))
        bar.add_xaxis(pivot_data.index.tolist())
        
        for col in pivot_data.columns:
            bar.add_yaxis(
                str(col),
                [round(val, 2) for val in pivot_data[col]],
                stack="stack1",
                label_opts=opts.LabelOpts(is_show=False)
            )
        
        bar.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{cat_col1} vs {cat_col2} - {num_col} 堆叠柱状图"),
            xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=45)),
            yaxis_opts=opts.AxisOpts(name=f"{num_col} (总和)"),
            legend_opts=opts.LegendOpts(pos_top="5%"),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "stacked_bar_chart_pyecharts.html"
        bar.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_stacked_bar_chart_bokeh(self) -> str:
        """使用bokeh创建堆叠柱状图"""
        if len(self.categorical_columns) < 2 or not self.numeric_columns:
            return None
        
        cat_col1 = self.categorical_columns[0]
        cat_col2 = self.categorical_columns[1]
        num_col = self.numeric_columns[0]
        
        # 创建透视表
        pivot_data = self.processed_data.pivot_table(
            values=num_col, index=cat_col1, columns=cat_col2, aggfunc='sum'
        ).fillna(0)
        
        categories = pivot_data.index.tolist()
        subcategories = pivot_data.columns.tolist()
        colors = Category20[min(20, len(subcategories))]
        
        p = bk.figure(x_range=categories, 
                     title=f"{cat_col1} vs {cat_col2} - {num_col} 堆叠柱状图",
                     width=800, height=600,
                     toolbar_location="above")
        
        # 计算堆叠位置
        bottom = np.zeros(len(categories))
        for i, subcat in enumerate(subcategories):
            values = pivot_data[subcat].values
            p.vbar(x=categories, top=values, bottom=bottom, width=0.8,
                   color=colors[i % len(colors)], legend_label=str(subcat))
            bottom += values
        
        p.xaxis.major_label_orientation = 45
        p.xgrid.grid_line_color = None
        p.legend.location = "top_left"
        p.legend.orientation = "vertical"
        
        filename = self.output_dir / "stacked_bar_chart_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 误差棒图 (Error Bar Plot) ====================
    def create_error_bar_plot_matplotlib(self) -> str:
        """使用matplotlib创建误差棒图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_stats = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'std', 'sem']).reset_index()
        
        # 绘制误差棒图
        ax.errorbar(range(len(grouped_stats)), grouped_stats['mean'], 
                   yerr=grouped_stats['sem'], fmt='o', capsize=5, capthick=2,
                   markersize=8, linewidth=2, color='steelblue')
        
        ax.set_xlabel(cat_col, fontsize=12)
        ax.set_ylabel(f'{num_col} (平均值 ± 标准误)', fontsize=12)
        ax.set_title(f'{cat_col} vs {num_col} - 误差棒图 (标准误)', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(grouped_stats)))
        ax.set_xticklabels(grouped_stats[cat_col], rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, (mean, sem) in enumerate(zip(grouped_stats['mean'], grouped_stats['sem'])):
            ax.text(i, mean + sem + (max(grouped_stats['mean']) * 0.02), 
                   f'{mean:.1f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        filename = self.output_dir / "error_bar_plot_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_error_bar_plot_seaborn(self) -> str:
        """使用seaborn创建误差棒图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        plt.figure(figsize=(12, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 使用seaborn的pointplot
        ax = sns.pointplot(data=self.processed_data, x=cat_col, y=num_col, 
                          ci=95, capsize=0.1, join=False, 
                          color='steelblue', scale=1.2)
        
        plt.title(f'{cat_col} vs {num_col} - 误差棒图 (95%置信区间)', 
                 fontsize=14, fontweight='bold')
        plt.xlabel(cat_col, fontsize=12)
        plt.ylabel(f'{num_col} (平均值)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = self.output_dir / "error_bar_plot_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_error_bar_plot_plotly(self) -> str:
        """使用plotly创建误差棒图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_stats = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'std', 'sem']).reset_index()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=grouped_stats[cat_col],
            y=grouped_stats['mean'],
            error_y=dict(
                type='data',
                array=grouped_stats['sem'],
                visible=True,
                thickness=2,
                width=5
            ),
            mode='markers',
            marker=dict(size=10, color='steelblue'),
            name=f'{num_col} 平均值',
            text=[f'{val:.1f}' for val in grouped_stats['mean']],
            textposition='top center'
        ))
        
        fig.update_layout(
            title=f'{cat_col} vs {num_col} - 误差棒图 (标准误)',
            xaxis_title=cat_col,
            yaxis_title=f'{num_col} (平均值 ± 标准误)',
            template='plotly_white',
            font=dict(size=12),
            height=600,
            showlegend=False
        )
        
        filename = self.output_dir / "error_bar_plot_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_error_bar_plot_pyecharts(self) -> str:
        """使用pyecharts创建误差棒图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_stats = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'std', 'sem']).reset_index()
        
        # pyecharts的散点图模拟误差棒
        scatter = Scatter(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1200px", height="600px"))
        scatter.add_xaxis(grouped_stats[cat_col].tolist())
        
        # 添加平均值点
        scatter.add_yaxis(
            f"{num_col} 平均值",
            [round(val, 2) for val in grouped_stats['mean']],
            symbol_size=10,
            label_opts=opts.LabelOpts(is_show=True, position="top")
        )
        
        scatter.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{cat_col} vs {num_col} - 误差棒图"),
            xaxis_opts=opts.AxisOpts(name=cat_col, axislabel_opts=opts.LabelOpts(rotate=45)),
            yaxis_opts=opts.AxisOpts(name=f"{num_col} (平均值)"),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "error_bar_plot_pyecharts.html"
        scatter.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_error_bar_plot_bokeh(self) -> str:
        """使用bokeh创建误差棒图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组统计
        grouped_stats = self.processed_data.groupby(cat_col)[num_col].agg(['mean', 'std', 'sem']).reset_index()
        
        source = ColumnDataSource(grouped_stats)
        
        p = bk.figure(x_range=grouped_stats[cat_col].tolist(),
                     title=f"{cat_col} vs {num_col} - 误差棒图 (标准误)",
                     width=800, height=600,
                     toolbar_location="above")
        
        # 绘制点
        p.circle(x=cat_col, y='mean', size=10, source=source, color='steelblue')
        
        # 绘制误差棒
        p.segment(x0=cat_col, y0='mean', x1=cat_col, 
                 y1=grouped_stats['mean'] + grouped_stats['sem'], 
                 source=source, line_width=2, color='black')
        p.segment(x0=cat_col, y0='mean', x1=cat_col, 
                 y1=grouped_stats['mean'] - grouped_stats['sem'], 
                 source=source, line_width=2, color='black')
        
        # 添加误差棒帽
        for i, row in grouped_stats.iterrows():
            p.segment(x0=i-0.1, y0=row['mean'] + row['sem'], 
                     x1=i+0.1, y1=row['mean'] + row['sem'], 
                     line_width=2, color='black')
            p.segment(x0=i-0.1, y0=row['mean'] - row['sem'], 
                     x1=i+0.1, y1=row['mean'] - row['sem'], 
                     line_width=2, color='black')
        
        p.xaxis.major_label_orientation = 45
        p.add_tools(HoverTool(tooltips=[(cat_col, f"@{cat_col}"), 
                                       ("平均值", "@mean{0.00}"), 
                                       ("标准误", "@sem{0.00}")]))
        
        filename = self.output_dir / "error_bar_plot_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 点图 (Dot Plot) ====================
    def create_dot_plot_matplotlib(self) -> str:
        """使用matplotlib创建点图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组均值
        grouped_data = self.processed_data.groupby(cat_col)[num_col].mean().sort_values()
        
        # 绘制点图
        y_pos = range(len(grouped_data))
        ax.scatter(grouped_data.values, y_pos, s=100, alpha=0.7, color='steelblue')
        
        # 添加连接线
        for i, (cat, val) in enumerate(grouped_data.items()):
            ax.plot([0, val], [i, i], 'k--', alpha=0.5, linewidth=1)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(grouped_data.index)
        ax.set_xlabel(f'{num_col} (平均值)', fontsize=12)
        ax.set_ylabel(cat_col, fontsize=12)
        ax.set_title(f'{cat_col} vs {num_col} - 点图', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # 添加数值标签
        for i, val in enumerate(grouped_data.values):
            ax.text(val + max(grouped_data.values) * 0.01, i, f'{val:.1f}', 
                   va='center', fontsize=10)
        
        plt.tight_layout()
        filename = self.output_dir / "dot_plot_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_dot_plot_seaborn(self) -> str:
        """使用seaborn创建点图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        plt.figure(figsize=(10, 8))
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 使用seaborn的pointplot，但设置为水平
        ax = sns.pointplot(data=self.processed_data, y=cat_col, x=num_col, 
                          join=False, ci=None, color='steelblue', scale=1.2)
        
        plt.title(f'{cat_col} vs {num_col} - 点图', fontsize=14, fontweight='bold')
        plt.xlabel(f'{num_col} (平均值)', fontsize=12)
        plt.ylabel(cat_col, fontsize=12)
        plt.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        filename = self.output_dir / "dot_plot_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_dot_plot_plotly(self) -> str:
        """使用plotly创建点图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组均值
        grouped_data = self.processed_data.groupby(cat_col)[num_col].mean().sort_values()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=grouped_data.values,
            y=grouped_data.index,
            mode='markers',
            marker=dict(size=12, color='steelblue'),
            name=f'{num_col} 平均值',
            text=[f'{val:.1f}' for val in grouped_data.values],
            textposition='middle right'
        ))
        
        # 添加连接线
        for i, (cat, val) in enumerate(grouped_data.items()):
            fig.add_shape(
                type="line",
                x0=0, y0=cat, x1=val, y1=cat,
                line=dict(color="gray", width=1, dash="dash")
            )
        
        fig.update_layout(
            title=f'{cat_col} vs {num_col} - 点图',
            xaxis_title=f'{num_col} (平均值)',
            yaxis_title=cat_col,
            template='plotly_white',
            font=dict(size=12),
            height=600,
            showlegend=False
        )
        
        filename = self.output_dir / "dot_plot_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_dot_plot_pyecharts(self) -> str:
        """使用pyecharts创建点图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组均值
        grouped_data = self.processed_data.groupby(cat_col)[num_col].mean().sort_values()
        
        scatter = Scatter(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1000px", height="600px"))
        
        # 转换为散点图数据格式
        data_points = [[val, i] for i, val in enumerate(grouped_data.values)]
        
        scatter.add_xaxis([f'{val:.1f}' for val in grouped_data.values])
        scatter.add_yaxis(
            f"{num_col} 平均值",
            data_points,
            symbol_size=10,
            label_opts=opts.LabelOpts(is_show=True, position="right")
        )
        
        scatter.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{cat_col} vs {num_col} - 点图"),
            xaxis_opts=opts.AxisOpts(name=f"{num_col} (平均值)"),
            yaxis_opts=opts.AxisOpts(
                name=cat_col,
                axislabel_opts=opts.LabelOpts(formatter="{value}"),
                type_="category",
                data=grouped_data.index.tolist()
            ),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "dot_plot_pyecharts.html"
        scatter.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_dot_plot_bokeh(self) -> str:
        """使用bokeh创建点图"""
        if not self.categorical_columns or not self.numeric_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_col = self.numeric_columns[0]
        
        # 计算分组均值
        grouped_data = self.processed_data.groupby(cat_col)[num_col].mean().sort_values()
        
        categories = grouped_data.index.tolist()
        values = grouped_data.values
        
        source = ColumnDataSource(data=dict(
            categories=categories,
            values=values,
            y_pos=list(range(len(categories)))
        ))
        
        p = bk.figure(y_range=categories,
                     title=f"{cat_col} vs {num_col} - 点图",
                     width=800, height=600,
                     toolbar_location="above")
        
        # 绘制点
        p.circle(x='values', y='categories', size=12, source=source, color='steelblue')
        
        # 添加连接线
        for i, (cat, val) in enumerate(zip(categories, values)):
            p.segment(x0=0, y0=cat, x1=val, y1=cat, 
                     line_width=1, line_dash='dashed', color='gray')
        
        p.xgrid.grid_line_color = None
        p.add_tools(HoverTool(tooltips=[(cat_col, "@categories"), 
                                       ("平均值", "@values{0.00}")]))
        
        filename = self.output_dir / "dot_plot_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 雷达图 (Radar Chart) ====================
    def create_radar_chart_matplotlib(self) -> str:
        """使用matplotlib创建雷达图"""
        if len(self.numeric_columns) < 3 or not self.categorical_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        cat_col = self.categorical_columns[0]
        num_cols = self.numeric_columns[:6]  # 最多使用6个数值列
        
        # 计算分组均值并标准化
        grouped_data = self.processed_data.groupby(cat_col)[num_cols].mean()
        
        # 标准化数据到0-1范围
        scaler = StandardScaler()
        normalized_data = pd.DataFrame(
            scaler.fit_transform(grouped_data.T).T,
            index=grouped_data.index,
            columns=grouped_data.columns
        )
        
        # 设置角度
        angles = np.linspace(0, 2 * np.pi, len(num_cols), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(normalized_data)))
        
        for i, (category, values) in enumerate(normalized_data.iterrows()):
            values_list = values.tolist()
            values_list += values_list[:1]  # 闭合图形
            
            ax.plot(angles, values_list, 'o-', linewidth=2, 
                   label=category, color=colors[i])
            ax.fill(angles, values_list, alpha=0.25, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(num_cols)
        ax.set_ylim(0, 1)
        ax.set_title(f'{cat_col} - 多维度雷达图', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        filename = self.output_dir / "radar_chart_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_radar_chart_seaborn(self) -> str:
        """使用seaborn创建雷达图（通过matplotlib实现）"""
        if len(self.numeric_columns) < 3 or not self.categorical_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        cat_col = self.categorical_columns[0]
        num_cols = self.numeric_columns[:6]  # 最多使用6个数值列
        
        # 计算分组均值并标准化
        grouped_data = self.processed_data.groupby(cat_col)[num_cols].mean()
        
        # 标准化数据到0-1范围
        scaler = StandardScaler()
        normalized_data = pd.DataFrame(
            scaler.fit_transform(grouped_data.T).T,
            index=grouped_data.index,
            columns=grouped_data.columns
        )
        
        # 设置角度
        angles = np.linspace(0, 2 * np.pi, len(num_cols), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形
        
        colors = sns.color_palette("Set2", len(normalized_data))
        
        for i, (category, values) in enumerate(normalized_data.iterrows()):
            values_list = values.tolist()
            values_list += values_list[:1]  # 闭合图形
            
            ax.plot(angles, values_list, 'o-', linewidth=2, 
                   label=category, color=colors[i])
            ax.fill(angles, values_list, alpha=0.25, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(num_cols)
        ax.set_ylim(0, 1)
        ax.set_title(f'{cat_col} - 多维度雷达图', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
        
        plt.tight_layout()
        filename = self.output_dir / "radar_chart_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_radar_chart_plotly(self) -> str:
        """使用plotly创建雷达图"""
        if len(self.numeric_columns) < 3 or not self.categorical_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_cols = self.numeric_columns[:6]  # 最多使用6个数值列
        
        # 计算分组均值并标准化
        grouped_data = self.processed_data.groupby(cat_col)[num_cols].mean()
        
        # 标准化数据到0-100范围
        scaler = StandardScaler()
        normalized_data = pd.DataFrame(
            scaler.fit_transform(grouped_data.T).T * 50 + 50,  # 转换到0-100范围
            index=grouped_data.index,
            columns=grouped_data.columns
        )
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        for i, (category, values) in enumerate(normalized_data.iterrows()):
            fig.add_trace(go.Scatterpolar(
                r=values.tolist(),
                theta=num_cols,
                fill='toself',
                name=category,
                line_color=colors[i % len(colors)]
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )),
            showlegend=True,
            title=f'{cat_col} - 多维度雷达图',
            font=dict(size=12),
            height=600
        )
        
        filename = self.output_dir / "radar_chart_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_radar_chart_pyecharts(self) -> str:
        """使用pyecharts创建雷达图"""
        if len(self.numeric_columns) < 3 or not self.categorical_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_cols = self.numeric_columns[:6]  # 最多使用6个数值列
        
        # 计算分组均值并标准化
        grouped_data = self.processed_data.groupby(cat_col)[num_cols].mean()
        
        # 标准化数据到0-100范围
        scaler = StandardScaler()
        normalized_data = pd.DataFrame(
            scaler.fit_transform(grouped_data.T).T * 50 + 50,  # 转换到0-100范围
            index=grouped_data.index,
            columns=grouped_data.columns
        )
        
        radar = Radar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="800px", height="600px"))
        
        # 设置雷达图的指标
        radar.add_schema(
            schema=[
                opts.RadarIndicatorItem(name=col, max_=100) 
                for col in num_cols
            ]
        )
        
        # 添加数据
        for category, values in normalized_data.iterrows():
            radar.add(
                category,
                [values.tolist()],
                label_opts=opts.LabelOpts(is_show=False)
            )
        
        radar.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{cat_col} - 多维度雷达图"),
            legend_opts=opts.LegendOpts()
        )
        
        filename = self.output_dir / "radar_chart_pyecharts.html"
        radar.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_radar_chart_bokeh(self) -> str:
        """使用bokeh创建雷达图（简化版本）"""
        if len(self.numeric_columns) < 3 or not self.categorical_columns:
            return None
        
        cat_col = self.categorical_columns[0]
        num_cols = self.numeric_columns[:6]  # 最多使用6个数值列
        
        # 计算分组均值
        grouped_data = self.processed_data.groupby(cat_col)[num_cols].mean()
        
        # 创建简化的多维度比较图
        p = bk.figure(title=f"{cat_col} - 多维度比较图",
                     width=800, height=600,
                     toolbar_location="above")
        
        colors = Category20[min(20, len(grouped_data))]
        
        for i, (category, values) in enumerate(grouped_data.iterrows()):
            p.line(range(len(num_cols)), values.values, 
                  legend_label=category, line_width=2, 
                  color=colors[i % len(colors)])
            p.circle(range(len(num_cols)), values.values, 
                    size=8, color=colors[i % len(colors)])
        
        p.xaxis.ticker = list(range(len(num_cols)))
        p.xaxis.major_label_overrides = {i: col for i, col in enumerate(num_cols)}
        p.xaxis.major_label_orientation = 45
        p.legend.location = "top_left"
        
        filename = self.output_dir / "radar_chart_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)

    # ==================== 瀑布图 (Waterfall Chart) ====================
    def create_waterfall_chart_matplotlib(self) -> str:
        """使用matplotlib创建瀑布图"""
        if not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        num_col = self.numeric_columns[0]
        
        # 如果有时间列，按时间排序；否则使用索引
        if 'date' in self.processed_data.columns or 'time' in self.processed_data.columns:
            time_col = 'date' if 'date' in self.processed_data.columns else 'time'
            data_sorted = self.processed_data.sort_values(time_col)
        else:
            data_sorted = self.processed_data.head(10)  # 取前10行
        
        values = data_sorted[num_col].values
        changes = np.diff(values, prepend=0)
        cumulative = np.cumsum(changes)
        
        # 绘制瀑布图
        colors = ['green' if x >= 0 else 'red' for x in changes]
        
        for i in range(len(values)):
            if i == 0:
                ax.bar(i, values[i], color='blue', alpha=0.7, label='起始值')
            else:
                bottom = cumulative[i-1] if changes[i] >= 0 else cumulative[i]
                height = abs(changes[i])
                ax.bar(i, height, bottom=bottom, color=colors[i], alpha=0.7)
        
        # 添加连接线
        for i in range(len(values)-1):
            ax.plot([i+0.4, i+0.6], [cumulative[i], cumulative[i]], 'k--', alpha=0.5)
        
        ax.set_xlabel('时间点', fontsize=12)
        ax.set_ylabel(f'{num_col} 累积变化', fontsize=12)
        ax.set_title(f'{num_col} - 瀑布图', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([f'T{i}' for i in range(len(values))], rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加图例
        ax.bar([], [], color='green', alpha=0.7, label='增加')
        ax.bar([], [], color='red', alpha=0.7, label='减少')
        ax.legend()
        
        plt.tight_layout()
        filename = self.output_dir / "waterfall_chart_matplotlib.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_waterfall_chart_seaborn(self) -> str:
        """使用seaborn创建瀑布图（通过matplotlib实现）"""
        if not self.numeric_columns:
            return None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        num_col = self.numeric_columns[0]
        
        # 如果有时间列，按时间排序；否则使用索引
        if 'date' in self.processed_data.columns or 'time' in self.processed_data.columns:
            time_col = 'date' if 'date' in self.processed_data.columns else 'time'
            data_sorted = self.processed_data.sort_values(time_col)
        else:
            data_sorted = self.processed_data.head(10)  # 取前10行
        
        values = data_sorted[num_col].values
        changes = np.diff(values, prepend=0)
        cumulative = np.cumsum(changes)
        
        # 使用seaborn颜色调色板
        colors = sns.color_palette("RdYlGn", len(changes))
        
        for i in range(len(values)):
            if i == 0:
                ax.bar(i, values[i], color=colors[0], alpha=0.8, label='起始值')
            else:
                bottom = cumulative[i-1] if changes[i] >= 0 else cumulative[i]
                height = abs(changes[i])
                color = colors[-1] if changes[i] >= 0 else colors[0]
                ax.bar(i, height, bottom=bottom, color=color, alpha=0.8)
        
        # 添加连接线
        for i in range(len(values)-1):
            ax.plot([i+0.4, i+0.6], [cumulative[i], cumulative[i]], 'k--', alpha=0.5)
        
        ax.set_xlabel('时间点', fontsize=12)
        ax.set_ylabel(f'{num_col} 累积变化', fontsize=12)
        ax.set_title(f'{num_col} - 瀑布图', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels([f'T{i}' for i in range(len(values))], rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        filename = self.output_dir / "waterfall_chart_seaborn.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        return self._get_relative_filename(filename)

    def create_waterfall_chart_plotly(self) -> str:
        """使用plotly创建瀑布图"""
        if not self.numeric_columns:
            return None
        
        num_col = self.numeric_columns[0]
        
        # 如果有时间列，按时间排序；否则使用索引
        if 'date' in self.processed_data.columns or 'time' in self.processed_data.columns:
            time_col = 'date' if 'date' in self.processed_data.columns else 'time'
            data_sorted = self.processed_data.sort_values(time_col)
        else:
            data_sorted = self.processed_data.head(10)  # 取前10行
        
        values = data_sorted[num_col].values
        changes = np.diff(values, prepend=0)
        
        # 创建瀑布图
        fig = go.Figure(go.Waterfall(
            name="瀑布图",
            orientation="v",
            measure=["absolute"] + ["relative"] * (len(changes) - 1),
            x=[f'T{i}' for i in range(len(values))],
            y=changes,
            text=[f'{val:.1f}' for val in changes],
            textposition="outside",
            connector={"line": {"color": "rgb(63, 63, 63)"}},
        ))
        
        fig.update_layout(
            title=f'{num_col} - 瀑布图',
            xaxis_title='时间点',
            yaxis_title=f'{num_col} 变化量',
            template='plotly_white',
            font=dict(size=12),
            height=600
        )
        
        filename = self.output_dir / "waterfall_chart_plotly.html"
        fig.write_html(filename)
        
        return self._get_relative_filename(filename)

    def create_waterfall_chart_pyecharts(self) -> str:
        """使用pyecharts创建瀑布图（使用漏斗图模拟）"""
        if not self.numeric_columns:
            return None
        
        num_col = self.numeric_columns[0]
        
        # 如果有时间列，按时间排序；否则使用索引
        if 'date' in self.processed_data.columns or 'time' in self.processed_data.columns:
            time_col = 'date' if 'date' in self.processed_data.columns else 'time'
            data_sorted = self.processed_data.sort_values(time_col)
        else:
            data_sorted = self.processed_data.head(10)  # 取前10行
        
        values = data_sorted[num_col].values
        changes = np.diff(values, prepend=0)
        
        # 使用柱状图模拟瀑布图
        bar = Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1200px", height="600px"))
        bar.add_xaxis([f'T{i}' for i in range(len(values))])
        bar.add_yaxis(
            f"{num_col} 变化",
            [round(val, 2) for val in changes],
            label_opts=opts.LabelOpts(is_show=True, position="top")
        )
        
        bar.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{num_col} - 瀑布图"),
            xaxis_opts=opts.AxisOpts(name="时间点"),
            yaxis_opts=opts.AxisOpts(name=f"{num_col} 变化量"),
            toolbox_opts=opts.ToolboxOpts()
        )
        
        filename = self.output_dir / "waterfall_chart_pyecharts.html"
        bar.render(str(filename))
        
        return self._get_relative_filename(filename)

    def create_waterfall_chart_bokeh(self) -> str:
        """使用bokeh创建瀑布图"""
        if not self.numeric_columns:
            return None
        
        num_col = self.numeric_columns[0]
        
        # 如果有时间列，按时间排序；否则使用索引
        if 'date' in self.processed_data.columns or 'time' in self.processed_data.columns:
            time_col = 'date' if 'date' in self.processed_data.columns else 'time'
            data_sorted = self.processed_data.sort_values(time_col)
        else:
            data_sorted = self.processed_data.head(10)  # 取前10行
        
        values = data_sorted[num_col].values
        changes = np.diff(values, prepend=0)
        cumulative = np.cumsum(changes)
        
        x_labels = [f'T{i}' for i in range(len(values))]
        colors = ['green' if x >= 0 else 'red' for x in changes]
        colors[0] = 'blue'  # 起始值用蓝色
        
        source = ColumnDataSource(data=dict(
            x=x_labels,
            changes=changes,
            cumulative=cumulative,
            colors=colors
        ))
        
        p = bk.figure(x_range=x_labels,
                     title=f"{num_col} - 瀑布图",
                     width=800, height=600,
                     toolbar_location="above")
        
        p.vbar(x='x', top='changes', width=0.8, source=source, color='colors')
        
        p.xaxis.major_label_orientation = 45
        p.xgrid.grid_line_color = None
        p.add_tools(HoverTool(tooltips=[("时间点", "@x"), 
                                       ("变化量", "@changes{0.00}"), 
                                       ("累积值", "@cumulative{0.00}")]))
        
        filename = self.output_dir / "waterfall_chart_bokeh.html"
        bk.output_file(filename)
        bk.save(p)
        
        return self._get_relative_filename(filename)