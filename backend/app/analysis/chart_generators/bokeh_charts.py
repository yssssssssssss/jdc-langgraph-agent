import pandas as pd
import numpy as np
from bokeh.plotting import figure, save, output_file
from bokeh.models import HoverTool, ColumnDataSource
from bokeh.layouts import gridplot, column
from pathlib import Path
from typing import List

def generate_bokeh_charts(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str], output_dir: Path) -> List[str]:
    """
    Generates an interactive dashboard using Bokeh.

    Args:
        df (pd.DataFrame): The input DataFrame.
        numeric_cols (List[str]): A list of numeric column names for analysis.
        output_dir (Path): The directory to save the generated charts.

    Returns:
        List[str]: A list of filenames for the generated charts.
    """
    print("[Bokeh] Generating professional interactive dashboard...")
    charts = []

    if len(numeric_cols) < 2:
        print("⚠️ [Bokeh] At least 2 numeric columns are required, skipping chart generation.")
        return charts

def generate_bokeh_trend_charts(df: pd.DataFrame, numeric_cols: List[str], output_dir: Path) -> List[str]:
    """
    生成趋势分析图表 (Bokeh)
    """
    print("[Bokeh] Generating trend analysis charts...")
    charts = []
    
    if not numeric_cols:
        print("[Bokeh] No numeric columns available for trend analysis.")
        return charts
    
    # 预处理数据 - 识别时间列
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
    processed_df = df.copy()
    if time_cols:
        time_col = time_cols[0]
        try:
            processed_df[time_col] = pd.to_datetime(processed_df[time_col])
            processed_df = processed_df.set_index(time_col).sort_index()
        except:
            pass
    
    # 处理缺失值
    processed_df = processed_df.fillna(method='ffill').fillna(method='bfill')
    
    # 限制处理的列数和数据量
    trend_cols = numeric_cols[:2]
    sample_size = min(200, len(processed_df))
    processed_df = processed_df.head(sample_size)
    
    plots = []
    
    for col in trend_cols:
        if col not in processed_df.columns:
            continue
            
        data = processed_df[col].dropna()
        if len(data) < 5:
            continue
        
        # 1. 交互式折线图 + 移动平均
        try:
            p = figure(
                title=f"{col} - 趋势分析 (Bokeh)",
                x_axis_label="时间/索引",
                y_axis_label=col,
                width=800,
                height=400,
                tools="pan,wheel_zoom,box_zoom,reset,save"
            )
            
            # 准备数据
            x_data = list(range(len(data)))
            y_data = data.values
            
            # 原始数据线
            source = ColumnDataSource(data=dict(x=x_data, y=y_data, index=data.index))
            line = p.line('x', 'y', source=source, line_width=2, color='#2E86AB', legend_label='原始数据')
            
            # 添加悬停工具
            hover = HoverTool(
                tooltips=[("索引", "@index"), ("值", "@y{0.00}")],
                renderers=[line]
            )
            p.add_tools(hover)
            
            # 移动平均
            if len(data) > 7:
                ma7 = data.rolling(window=7).mean()
                ma7_source = ColumnDataSource(data=dict(x=x_data, y=ma7.values))
                p.line('x', 'y', source=ma7_source, line_width=2, color='#A23B72', 
                      legend_label='7期移动平均', line_dash='dashed')
            
            # 趋势线
            z = np.polyfit(x_data, y_data, 1)
            p_trend = np.poly1d(z)
            trend_line = p_trend(x_data)
            trend_source = ColumnDataSource(data=dict(x=x_data, y=trend_line))
            p.line('x', 'y', source=trend_source, line_width=2, color='red', 
                  legend_label=f'线性趋势 (斜率={z[0]:.4f})', line_dash='dotted')
            
            p.legend.location = "top_left"
            p.legend.click_policy = "hide"
            plots.append(p)
            
        except Exception as e:
            print(f"  [Bokeh] Failed to generate trend chart for {col}: {e}")
        
        # 2. 面积图
        try:
            p_area = figure(
                title=f"{col} - 面积图 (Bokeh)",
                x_axis_label="时间/索引",
                y_axis_label=col,
                width=800,
                height=400,
                tools="pan,wheel_zoom,box_zoom,reset,save"
            )
            
            # 面积图
            x_data = list(range(len(data)))
            y_data = data.values
            
            # 创建面积图数据
            x_area = x_data + x_data[::-1]
            y_area = list(y_data) + [0] * len(y_data)
            
            area_source = ColumnDataSource(data=dict(x=x_area, y=y_area))
            p_area.patch('x', 'y', source=area_source, alpha=0.3, color='#2E86AB')
            
            # 边界线
            line_source = ColumnDataSource(data=dict(x=x_data, y=y_data, index=data.index))
            area_line = p_area.line('x', 'y', source=line_source, line_width=2, color='#2E86AB')
            
            # 添加悬停工具
            hover_area = HoverTool(
                tooltips=[("索引", "@index"), ("值", "@y{0.00}")],
                renderers=[area_line]
            )
            p_area.add_tools(hover_area)
            
            plots.append(p_area)
            
        except Exception as e:
            print(f"  [Bokeh] Failed to generate area chart for {col}: {e}")
    
    # 组合所有图表
    if plots:
        try:
            layout = column(*plots)
            
            chart_path = output_dir / 'bokeh_trend_analysis.html'
            output_file(str(chart_path), title="Bokeh 趋势分析仪表板")
            save(layout)
            charts.append(chart_path.name)
            print(f"  [Bokeh] Trend analysis dashboard saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Bokeh] Failed to save trend dashboard: {e}")
    
    return charts

    # Use a smaller sample for performance
    sample_df = df.sample(min(1000, len(df)))
    source = ColumnDataSource(sample_df)

    # 1. Interactive Scatter Plot
    p1 = figure(
        width=500, height=400,
        title=f"Bokeh - {numeric_cols[0]} vs {numeric_cols[1]}",
        tools="pan,wheel_zoom,box_zoom,reset,save"
    )
    p1.scatter(
        numeric_cols[0], numeric_cols[1], 
        source=source, size=8, alpha=0.6,
        color='navy'
    )
    hover = HoverTool(tooltips=[(col, f"@{col}") for col in numeric_cols[:4]])
    p1.add_tools(hover)

    # 2. Histogram
    hist, edges = np.histogram(df[numeric_cols[0]].dropna(), bins=50)
    p2 = figure(
        width=500, height=400,
        title=f"Bokeh - {numeric_cols[0]} Distribution",
        tools="pan,wheel_zoom,box_zoom,reset,save"
    )
    p2.quad(
        top=hist, bottom=0, left=edges[:-1], right=edges[1:],
        fill_color="skyblue", line_color="white", alpha=0.7
    )
    
    # Combine into a grid
    layout = gridplot([[p1, p2]])
    
    chart_path = output_dir / 'bokeh_dashboard.html'
    output_file(str(chart_path), title="Bokeh Interactive Dashboard")
    save(layout)
    charts.append(chart_path.name)
    print(f"  [Bokeh] Interactive dashboard saved: {chart_path.name}")
    
    return charts