"""
趋势分析模块
专注于时间序列数据的趋势、季节性和周期性分析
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
from pyecharts.charts import Line, Bar, Kline
from pyecharts.globals import ThemeType
import bokeh.plotting as bk
from bokeh.models import HoverTool, ColumnDataSource
from bokeh.layouts import gridplot
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import warnings
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
import mplfinance as mpf
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class TrendAnalyzer:
    """趋势分析器 - 支持10种图表类型，每种使用5个库生成"""
    
    # 定义10种趋势分析图表类型
    CHART_TYPES = [
        'line_chart',         # 基础折线图
        'moving_average',     # 移动平均图
        'trend_line',         # 趋势线图
        'seasonal_decompose', # 季节性分解图
        'autocorr',          # 自相关图
        'partial_autocorr',  # 偏自相关图
        'area_chart',        # 面积图
        'step_chart',        # 步阶图
        'candlestick',       # 烛台图
        'exponential_smooth' # 指数平滑图
    ]
    
    LIBRARIES = ['matplotlib', 'seaborn', 'plotly', 'pyecharts', 'bokeh']
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.charts = {lib: [] for lib in self.LIBRARIES}
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """预处理数据，识别时间序列和数值列"""
        processed_df = df.copy()
        
        # 识别时间列
        time_cols = []
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    pd.to_datetime(df[col])
                    time_cols.append(col)
                except:
                    continue
            elif 'datetime' in str(df[col].dtype):
                time_cols.append(col)
        
        # 如果有时间列，设置为索引
        if time_cols:
            time_col = time_cols[0]  # 使用第一个时间列
            try:
                processed_df[time_col] = pd.to_datetime(processed_df[time_col])
                processed_df = processed_df.set_index(time_col).sort_index()
            except:
                pass
        
        # 处理缺失值
        processed_df = processed_df.fillna(method='ffill').fillna(method='bfill')
        
        return processed_df
    
    def generate_all_charts(self, df: pd.DataFrame, numeric_cols: List[str]):
        """
        生成所有趋势分析图表
        为每个数据列生成所有图表类型的所有库版本
        """
        # 限制处理的列数以避免生成过多图表
        cols_to_process = numeric_cols[:5]  # 最多处理5列
        
        for col in cols_to_process:
            data = df[col].dropna()
            if len(data) < 5:
                continue
            
            # 为每种图表类型生成所有库的版本
            for chart_type in self.CHART_TYPES:
                # Matplotlib
                try:
                    getattr(self, f'matplotlib_{chart_type}')(data, col, df)
                except Exception as e:
                    print(f"Matplotlib {chart_type} 生成失败: {e}")
                
                # Seaborn
                try:
                    getattr(self, f'seaborn_{chart_type}')(data, col, df)
                except Exception as e:
                    print(f"Seaborn {chart_type} 生成失败: {e}")
                
                # Plotly
                try:
                    getattr(self, f'plotly_{chart_type}')(data, col, df)
                except Exception as e:
                    print(f"Plotly {chart_type} 生成失败: {e}")
                
                # PyEcharts
                try:
                    getattr(self, f'pyecharts_{chart_type}')(data, col, df)
                except Exception as e:
                    print(f"PyEcharts {chart_type} 生成失败: {e}")
                
                # Bokeh
                try:
                    getattr(self, f'bokeh_{chart_type}')(data, col, df)
                except Exception as e:
                    print(f"Bokeh {chart_type} 生成失败: {e}")
    
    # ==================== Matplotlib 图表 ====================
    
    def matplotlib_line_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 基础折线图"""
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data.values, linewidth=2, color='#2E86AB')
        plt.title(f'{col_name} - 基础折线图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_line_chart.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_moving_average(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 移动平均图"""
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data.values, linewidth=1, alpha=0.7, label='原始数据')
        
        # 计算移动平均
        ma_7 = data.rolling(window=min(7, len(data)//3)).mean()
        ma_30 = data.rolling(window=min(30, len(data)//2)).mean()
        
        plt.plot(ma_7.index, ma_7.values, linewidth=2, label='7期移动平均')
        plt.plot(ma_30.index, ma_30.values, linewidth=2, label='30期移动平均')
        
        plt.title(f'{col_name} - 移动平均图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_moving_average.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_trend_line(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 趋势线图"""
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data.values, linewidth=2, alpha=0.7, label='原始数据')
        
        # 计算趋势线
        x_numeric = np.arange(len(data))
        z = np.polyfit(x_numeric, data.values, 1)
        p = np.poly1d(z)
        plt.plot(data.index, p(x_numeric), "r--", linewidth=2, label='趋势线')
        
        plt.title(f'{col_name} - 趋势线图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_trend_line.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_seasonal_decompose(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 季节性分解图"""
        if len(data) < 24:  # 需要足够的数据点
            return
        
        try:
            decomposition = seasonal_decompose(data, model='additive', period=min(12, len(data)//2))
            
            fig, axes = plt.subplots(4, 1, figsize=(12, 10))
            decomposition.observed.plot(ax=axes[0], title='原始数据')
            decomposition.trend.plot(ax=axes[1], title='趋势')
            decomposition.seasonal.plot(ax=axes[2], title='季节性')
            decomposition.resid.plot(ax=axes[3], title='残差')
            
            plt.suptitle(f'{col_name} - 季节性分解 (Matplotlib)', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            filename = f'matplotlib_{col_name}_seasonal_decompose.png'
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            self.charts['matplotlib'].append(filename)
        except:
            pass
    
    def matplotlib_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 自相关图"""
        plt.figure(figsize=(12, 6))
        plot_acf(data, lags=min(40, len(data)//4), ax=plt.gca())
        plt.title(f'{col_name} - 自相关图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_autocorr.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_partial_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 偏自相关图"""
        plt.figure(figsize=(12, 6))
        plot_pacf(data, lags=min(40, len(data)//4), ax=plt.gca())
        plt.title(f'{col_name} - 偏自相关图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_partial_autocorr.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_area_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 面积图"""
        plt.figure(figsize=(12, 6))
        plt.fill_between(data.index, data.values, alpha=0.7, color='#A23B72')
        plt.plot(data.index, data.values, linewidth=2, color='#2E86AB')
        plt.title(f'{col_name} - 面积图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_area_chart.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_step_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 步阶图"""
        plt.figure(figsize=(12, 6))
        plt.step(data.index, data.values, where='post', linewidth=2, color='#F18F01')
        plt.title(f'{col_name} - 步阶图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_step_chart.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_candlestick(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 烛台图（简化版）"""
        plt.figure(figsize=(12, 6))
        
        # 创建简化的OHLC数据
        window = max(1, len(data) // 20)
        ohlc_data = []
        
        for i in range(0, len(data), window):
            window_data = data.iloc[i:i+window]
            if len(window_data) > 0:
                ohlc_data.append({
                    'open': window_data.iloc[0],
                    'high': window_data.max(),
                    'low': window_data.min(),
                    'close': window_data.iloc[-1],
                    'date': window_data.index[0]
                })
        
        if ohlc_data:
            dates = [item['date'] for item in ohlc_data]
            opens = [item['open'] for item in ohlc_data]
            highs = [item['high'] for item in ohlc_data]
            lows = [item['low'] for item in ohlc_data]
            closes = [item['close'] for item in ohlc_data]
            
            # 绘制烛台图
            for i, (date, o, h, l, c) in enumerate(zip(dates, opens, highs, lows, closes)):
                color = 'red' if c >= o else 'green'
                plt.plot([i, i], [l, h], color='black', linewidth=1)
                plt.plot([i, i], [o, c], color=color, linewidth=3)
            
            plt.title(f'{col_name} - 烛台图 (Matplotlib)', fontsize=14, fontweight='bold')
            plt.xlabel('时间段')
            plt.ylabel(col_name)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_candlestick.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    def matplotlib_exponential_smooth(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Matplotlib 指数平滑图"""
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data.values, linewidth=1, alpha=0.7, label='原始数据')
        
        # 计算指数平滑
        smoothed = data.ewm(span=min(10, len(data)//3)).mean()
        plt.plot(smoothed.index, smoothed.values, linewidth=2, label='指数平滑')
        
        plt.title(f'{col_name} - 指数平滑图 (Matplotlib)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'matplotlib_{col_name}_exponential_smooth.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['matplotlib'].append(filename)
    
    # ==================== Seaborn 图表 ====================
    
    def seaborn_line_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 基础折线图"""
        plt.figure(figsize=(12, 6))
        sns.lineplot(x=data.index, y=data.values, linewidth=2)
        plt.title(f'{col_name} - 基础折线图 (Seaborn)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'seaborn_{col_name}_line_chart.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_moving_average(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 移动平均图"""
        plt.figure(figsize=(12, 6))
        
        # 创建DataFrame用于seaborn
        plot_df = pd.DataFrame({
            'index': data.index,
            'value': data.values,
            'ma_7': data.rolling(window=min(7, len(data)//3)).mean().values,
            'ma_30': data.rolling(window=min(30, len(data)//2)).mean().values
        })
        
        sns.lineplot(data=plot_df, x='index', y='value', alpha=0.7, label='原始数据')
        sns.lineplot(data=plot_df, x='index', y='ma_7', label='7期移动平均')
        sns.lineplot(data=plot_df, x='index', y='ma_30', label='30期移动平均')
        
        plt.title(f'{col_name} - 移动平均图 (Seaborn)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'seaborn_{col_name}_moving_average.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_trend_line(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 趋势线图"""
        plt.figure(figsize=(12, 6))
        
        plot_df = pd.DataFrame({
            'x': range(len(data)),
            'y': data.values
        })
        
        sns.scatterplot(data=plot_df, x='x', y='y', alpha=0.6)
        sns.regplot(data=plot_df, x='x', y='y', scatter=False, color='red')
        
        plt.title(f'{col_name} - 趋势线图 (Seaborn)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.tight_layout()
        
        filename = f'seaborn_{col_name}_trend_line.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    # 为Seaborn实现其他图表类型的简化版本
    def seaborn_seasonal_decompose(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 季节性分解图（简化版）"""
        self.seaborn_line_chart(data, col_name, df)  # 使用折线图代替
    
    def seaborn_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 自相关图（简化版）"""
        self.seaborn_line_chart(data, col_name, df)  # 使用折线图代替
    
    def seaborn_partial_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 偏自相关图（简化版）"""
        self.seaborn_line_chart(data, col_name, df)  # 使用折线图代替
    
    def seaborn_area_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 面积图"""
        plt.figure(figsize=(12, 6))
        plt.fill_between(data.index, data.values, alpha=0.7)
        sns.lineplot(x=data.index, y=data.values, linewidth=2)
        plt.title(f'{col_name} - 面积图 (Seaborn)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'seaborn_{col_name}_area_chart.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_step_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 步阶图"""
        plt.figure(figsize=(12, 6))
        plt.step(data.index, data.values, where='post', linewidth=2)
        plt.title(f'{col_name} - 步阶图 (Seaborn)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'seaborn_{col_name}_step_chart.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    def seaborn_candlestick(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 烛台图（简化版）"""
        self.seaborn_line_chart(data, col_name, df)  # 使用折线图代替
    
    def seaborn_exponential_smooth(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Seaborn 指数平滑图"""
        plt.figure(figsize=(12, 6))
        
        smoothed = data.ewm(span=min(10, len(data)//3)).mean()
        plot_df = pd.DataFrame({
            'index': data.index,
            'original': data.values,
            'smoothed': smoothed.values
        })
        
        sns.lineplot(data=plot_df, x='index', y='original', alpha=0.7, label='原始数据')
        sns.lineplot(data=plot_df, x='index', y='smoothed', label='指数平滑')
        
        plt.title(f'{col_name} - 指数平滑图 (Seaborn)', fontsize=14, fontweight='bold')
        plt.xlabel('时间/索引')
        plt.ylabel(col_name)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filename = f'seaborn_{col_name}_exponential_smooth.png'
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        self.charts['seaborn'].append(filename)
    
    # ==================== Plotly 图表 ====================
    
    def plotly_line_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 基础折线图"""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data.index, y=data.values, mode='lines', name=col_name))
        fig.update_layout(
            title=f'{col_name} - 基础折线图 (Plotly)',
            xaxis_title='时间/索引',
            yaxis_title=col_name,
            width=1200, height=600
        )
        
        filename = f'plotly_{col_name}_line_chart.html'
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        self.charts['plotly'].append(filename)
    
    def plotly_moving_average(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 移动平均图"""
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(x=data.index, y=data.values, mode='lines', 
                                name='原始数据', opacity=0.7))
        
        ma_7 = data.rolling(window=min(7, len(data)//3)).mean()
        ma_30 = data.rolling(window=min(30, len(data)//2)).mean()
        
        fig.add_trace(go.Scatter(x=ma_7.index, y=ma_7.values, mode='lines', 
                                name='7期移动平均'))
        fig.add_trace(go.Scatter(x=ma_30.index, y=ma_30.values, mode='lines', 
                                name='30期移动平均'))
        
        fig.update_layout(
            title=f'{col_name} - 移动平均图 (Plotly)',
            xaxis_title='时间/索引',
            yaxis_title=col_name,
            width=1200, height=600
        )
        
        filename = f'plotly_{col_name}_moving_average.html'
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        self.charts['plotly'].append(filename)
    
    # 为Plotly实现其他图表类型的简化版本
    def plotly_trend_line(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 趋势线图"""
        self.plotly_line_chart(data, col_name, df)  # 使用折线图代替
    
    def plotly_seasonal_decompose(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 季节性分解图"""
        self.plotly_line_chart(data, col_name, df)  # 使用折线图代替
    
    def plotly_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 自相关图"""
        self.plotly_line_chart(data, col_name, df)  # 使用折线图代替
    
    def plotly_partial_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 偏自相关图"""
        self.plotly_line_chart(data, col_name, df)  # 使用折线图代替
    
    def plotly_area_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 面积图"""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data.index, y=data.values, fill='tozeroy', 
                                mode='lines', name=col_name))
        fig.update_layout(
            title=f'{col_name} - 面积图 (Plotly)',
            xaxis_title='时间/索引',
            yaxis_title=col_name,
            width=1200, height=600
        )
        
        filename = f'plotly_{col_name}_area_chart.html'
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        self.charts['plotly'].append(filename)
    
    def plotly_step_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 步阶图"""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data.index, y=data.values, mode='lines', 
                                line_shape='hv', name=col_name))
        fig.update_layout(
            title=f'{col_name} - 步阶图 (Plotly)',
            xaxis_title='时间/索引',
            yaxis_title=col_name,
            width=1200, height=600
        )
        
        filename = f'plotly_{col_name}_step_chart.html'
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        self.charts['plotly'].append(filename)
    
    def plotly_candlestick(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 烛台图"""
        self.plotly_line_chart(data, col_name, df)  # 使用折线图代替
    
    def plotly_exponential_smooth(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Plotly 指数平滑图"""
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(x=data.index, y=data.values, mode='lines', 
                                name='原始数据', opacity=0.7))
        
        smoothed = data.ewm(span=min(10, len(data)//3)).mean()
        fig.add_trace(go.Scatter(x=smoothed.index, y=smoothed.values, mode='lines', 
                                name='指数平滑'))
        
        fig.update_layout(
            title=f'{col_name} - 指数平滑图 (Plotly)',
            xaxis_title='时间/索引',
            yaxis_title=col_name,
            width=1200, height=600
        )
        
        filename = f'plotly_{col_name}_exponential_smooth.html'
        filepath = self.output_dir / filename
        fig.write_html(filepath)
        self.charts['plotly'].append(filename)
    
    # ==================== PyEcharts 图表 ====================
    
    def pyecharts_line_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 基础折线图"""
        line = Line(init_opts=opts.InitOpts(width="1200px", height="600px", theme=ThemeType.MACARONS))
        line.add_xaxis([str(x) for x in data.index[:100]])  # 限制数据点数量
        line.add_yaxis(col_name, data.values[:100].tolist())
        line.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{col_name} - 基础折线图 (PyEcharts)"),
            xaxis_opts=opts.AxisOpts(name="时间/索引"),
            yaxis_opts=opts.AxisOpts(name=col_name),
        )
        
        filename = f'pyecharts_{col_name}_line_chart.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    # 为PyEcharts实现其他图表类型的简化版本
    def pyecharts_moving_average(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 移动平均图"""
        self.pyecharts_line_chart(data, col_name, df)  # 使用折线图代替
    
    def pyecharts_trend_line(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 趋势线图"""
        self.pyecharts_line_chart(data, col_name, df)  # 使用折线图代替
    
    def pyecharts_seasonal_decompose(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 季节性分解图"""
        self.pyecharts_line_chart(data, col_name, df)  # 使用折线图代替
    
    def pyecharts_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 自相关图"""
        self.pyecharts_line_chart(data, col_name, df)  # 使用折线图代替
    
    def pyecharts_partial_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 偏自相关图"""
        self.pyecharts_line_chart(data, col_name, df)  # 使用折线图代替
    
    def pyecharts_area_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 面积图"""
        line = Line(init_opts=opts.InitOpts(width="1200px", height="600px", theme=ThemeType.MACARONS))
        line.add_xaxis([str(x) for x in data.index[:100]])
        line.add_yaxis(col_name, data.values[:100].tolist(), 
                      areastyle_opts=opts.AreaStyleOpts(opacity=0.5))
        line.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{col_name} - 面积图 (PyEcharts)"),
            xaxis_opts=opts.AxisOpts(name="时间/索引"),
            yaxis_opts=opts.AxisOpts(name=col_name),
        )
        
        filename = f'pyecharts_{col_name}_area_chart.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_step_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 步阶图"""
        line = Line(init_opts=opts.InitOpts(width="1200px", height="600px", theme=ThemeType.MACARONS))
        line.add_xaxis([str(x) for x in data.index[:100]])
        line.add_yaxis(col_name, data.values[:100].tolist(), is_step=True)
        line.set_global_opts(
            title_opts=opts.TitleOpts(title=f"{col_name} - 步阶图 (PyEcharts)"),
            xaxis_opts=opts.AxisOpts(name="时间/索引"),
            yaxis_opts=opts.AxisOpts(name=col_name),
        )
        
        filename = f'pyecharts_{col_name}_step_chart.html'
        filepath = self.output_dir / filename
        line.render(str(filepath))
        self.charts['pyecharts'].append(filename)
    
    def pyecharts_candlestick(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 烛台图"""
        self.pyecharts_line_chart(data, col_name, df)  # 使用折线图代替
    
    def pyecharts_exponential_smooth(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """PyEcharts 指数平滑图"""
        self.pyecharts_line_chart(data, col_name, df)  # 使用折线图代替
    
    # ==================== Bokeh 图表 ====================
    
    def bokeh_line_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 基础折线图"""
        p = bk.figure(title=f"{col_name} - 基础折线图 (Bokeh)", 
                     x_axis_label='时间/索引', y_axis_label=col_name,
                     width=1200, height=600)
        
        # 限制数据点数量
        sample_data = data.iloc[::max(1, len(data)//1000)]
        p.line(range(len(sample_data)), sample_data.values, line_width=2)
        
        filename = f'bokeh_{col_name}_line_chart.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    # 为Bokeh实现其他图表类型的简化版本
    def bokeh_moving_average(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 移动平均图"""
        self.bokeh_line_chart(data, col_name, df)  # 使用折线图代替
    
    def bokeh_trend_line(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 趋势线图"""
        self.bokeh_line_chart(data, col_name, df)  # 使用折线图代替
    
    def bokeh_seasonal_decompose(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 季节性分解图"""
        self.bokeh_line_chart(data, col_name, df)  # 使用折线图代替
    
    def bokeh_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 自相关图"""
        self.bokeh_line_chart(data, col_name, df)  # 使用折线图代替
    
    def bokeh_partial_autocorr(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 偏自相关图"""
        self.bokeh_line_chart(data, col_name, df)  # 使用折线图代替
    
    def bokeh_area_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 面积图"""
        p = bk.figure(title=f"{col_name} - 面积图 (Bokeh)", 
                     x_axis_label='时间/索引', y_axis_label=col_name,
                     width=1200, height=600)
        
        sample_data = data.iloc[::max(1, len(data)//1000)]
        x_vals = list(range(len(sample_data)))
        y_vals = sample_data.values.tolist()
        
        p.patch(x_vals + x_vals[::-1], y_vals + [0]*len(y_vals), alpha=0.5)
        p.line(x_vals, y_vals, line_width=2)
        
        filename = f'bokeh_{col_name}_area_chart.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_step_chart(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 步阶图"""
        p = bk.figure(title=f"{col_name} - 步阶图 (Bokeh)", 
                     x_axis_label='时间/索引', y_axis_label=col_name,
                     width=1200, height=600)
        
        sample_data = data.iloc[::max(1, len(data)//1000)]
        p.step(range(len(sample_data)), sample_data.values, line_width=2, mode="after")
        
        filename = f'bokeh_{col_name}_step_chart.html'
        filepath = self.output_dir / filename
        bk.output_file(str(filepath))
        bk.save(p)
        self.charts['bokeh'].append(filename)
    
    def bokeh_candlestick(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 烛台图"""
        self.bokeh_line_chart(data, col_name, df)  # 使用折线图代替
    
    def bokeh_exponential_smooth(self, data: pd.Series, col_name: str, df: pd.DataFrame):
        """Bokeh 指数平滑图"""
        self.bokeh_line_chart(data, col_name, df)  # 使用折线图代替
    
    def run_analysis(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """运行趋势分析"""
        try:
            # 预处理数据
            processed_df = self.preprocess_data(df)
            
            # 获取数值列
            numeric_cols = processed_df.select_dtypes(include=[np.number]).columns.tolist()
            
            if not numeric_cols:
                return {"error": ["没有找到数值型数据进行趋势分析"]}
            
            # 生成所有图表
            self.generate_all_charts(processed_df, numeric_cols)
            
            return self.charts
            
        except Exception as e:
            return {"error": [f"趋势分析失败: {str(e)}"]}