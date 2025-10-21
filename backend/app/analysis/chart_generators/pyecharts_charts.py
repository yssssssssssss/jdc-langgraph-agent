import pandas as pd
import numpy as np
from pyecharts.charts import Bar, Radar, Line, Gauge, Kline
from pyecharts import options as opts
from pyecharts.globals import ThemeType
from pathlib import Path
from typing import List

def generate_pyecharts_charts(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str], output_dir: Path) -> List[str]:
    """
    Generates a set of Chinese-friendly business charts using Pyecharts.

    Args:
        df (pd.DataFrame): The input DataFrame.
        numeric_cols (List[str]): A list of numeric column names for analysis.
        output_dir (Path): The directory to save the generated charts.

    Returns:
        List[str]: A list of filenames for the generated charts.
    """
    print("[Pyecharts] Generating Chinese business charts...")
    charts = []

    if not numeric_cols:
        print("⚠️ [Pyecharts] No numeric columns available, skipping chart generation.")
        return charts

def generate_pyecharts_trend_charts(df: pd.DataFrame, numeric_cols: List[str], output_dir: Path) -> List[str]:
    """
    生成趋势分析图表 (Pyecharts)
    """
    print("[Pyecharts] Generating trend analysis charts...")
    charts = []
    
    if not numeric_cols:
        print("[Pyecharts] No numeric columns available for trend analysis.")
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
    
    # 限制处理的列数
    trend_cols = numeric_cols[:2]
    
    for col in trend_cols:
        if col not in processed_df.columns:
            continue
            
        data = processed_df[col].dropna()
        if len(data) < 5:
            continue
        
        # 1. 折线图 + 移动平均
        try:
            line_chart = Line(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1000px", height="600px"))
            
            # X轴数据 (时间或索引)
            x_data = [str(x) for x in data.index[:50]]  # 限制显示前50个点
            y_data = data.values[:50].tolist()
            
            # 原始数据
            line_chart.add_xaxis(x_data)
            line_chart.add_yaxis(
                series_name="原始数据",
                y_axis=y_data,
                is_smooth=True,
                line_color="#2E86AB",
                area_color="#2E86AB",
                is_fill=False
            )
            
            # 移动平均
            if len(data) > 7:
                ma7 = data.rolling(window=7).mean().values[:50].tolist()
                line_chart.add_yaxis(
                    series_name="7期移动平均",
                    y_axis=ma7,
                    is_smooth=True,
                    line_color="#A23B72",
                    linestyle_opts=opts.LineStyleOpts(width=2)
                )
            
            line_chart.set_global_opts(
                title_opts=opts.TitleOpts(title=f"{col} - 趋势分析 (Pyecharts)", subtitle="折线图 + 移动平均"),
                xaxis_opts=opts.AxisOpts(name="时间/索引", type_="category"),
                yaxis_opts=opts.AxisOpts(name=col),
                tooltip_opts=opts.TooltipOpts(trigger="axis"),
                legend_opts=opts.LegendOpts(pos_left="center", pos_top="5%"),
                datazoom_opts=[opts.DataZoomOpts(range_start=0, range_end=100)]
            )
            
            chart_path = output_dir / f'pyecharts_trend_{col}.html'
            line_chart.render(str(chart_path))
            charts.append(chart_path.name)
            print(f"  [Pyecharts] Trend line chart saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Pyecharts] Failed to generate trend chart for {col}: {e}")
        
        # 2. 面积图
        try:
            area_chart = Line(init_opts=opts.InitOpts(theme=ThemeType.VINTAGE, width="1000px", height="600px"))
            
            x_data = [str(x) for x in data.index[:50]]
            y_data = data.values[:50].tolist()
            
            area_chart.add_xaxis(x_data)
            area_chart.add_yaxis(
                series_name=col,
                y_axis=y_data,
                is_smooth=True,
                areastyle_opts=opts.AreaStyleOpts(opacity=0.5, color="#2E86AB"),
                line_color="#2E86AB",
                is_fill=True
            )
            
            # 添加趋势线
            x_numeric = np.arange(len(y_data))
            z = np.polyfit(x_numeric, y_data, 1)
            p = np.poly1d(z)
            trend_line = p(x_numeric).tolist()
            
            area_chart.add_yaxis(
                series_name=f"线性趋势 (斜率={z[0]:.4f})",
                y_axis=trend_line,
                is_smooth=False,
                line_color="red",
                linestyle_opts=opts.LineStyleOpts(type_="dashed", width=2),
                is_fill=False
            )
            
            area_chart.set_global_opts(
                title_opts=opts.TitleOpts(title=f"{col} - 面积图 + 趋势线 (Pyecharts)"),
                xaxis_opts=opts.AxisOpts(name="时间/索引", type_="category"),
                yaxis_opts=opts.AxisOpts(name=col),
                tooltip_opts=opts.TooltipOpts(trigger="axis"),
                legend_opts=opts.LegendOpts(pos_left="center", pos_top="5%"),
                datazoom_opts=[opts.DataZoomOpts(range_start=0, range_end=100)]
            )
            
            chart_path = output_dir / f'pyecharts_area_{col}.html'
            area_chart.render(str(chart_path))
            charts.append(chart_path.name)
            print(f"  [Pyecharts] Area chart saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Pyecharts] Failed to generate area chart for {col}: {e}")
    
    # 3. 如果有足够的数据，生成K线图样式的图表
    try:
        if len(numeric_cols) >= 4 and len(processed_df) > 10:
            # 模拟OHLC数据
            sample_data = processed_df[numeric_cols[:4]].dropna().head(30)
            if len(sample_data) > 5:
                kline_data = []
                x_data = []
                
                for i, (idx, row) in enumerate(sample_data.iterrows()):
                    values = sorted(row.values)
                    open_val = values[1]
                    high_val = values[3]
                    low_val = values[0]
                    close_val = values[2]
                    
                    kline_data.append([open_val, close_val, low_val, high_val])
                    x_data.append(str(idx))
                
                kline_chart = Kline(init_opts=opts.InitOpts(theme=ThemeType.DARK, width="1000px", height="600px"))
                kline_chart.add_xaxis(x_data)
                kline_chart.add_yaxis(
                    series_name="模拟K线图",
                    y_axis=kline_data,
                    itemstyle_opts=opts.ItemStyleOpts(
                        color="#ec0000",
                        color0="#00da3c",
                        border_color="#8A0000",
                        border_color0="#008F28"
                    )
                )
                
                kline_chart.set_global_opts(
                    title_opts=opts.TitleOpts(title="多维数据K线图样式 (Pyecharts)", subtitle="基于多个数值列模拟"),
                    xaxis_opts=opts.AxisOpts(type_="category"),
                    yaxis_opts=opts.AxisOpts(scale=True),
                    tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="cross"),
                    datazoom_opts=[opts.DataZoomOpts(range_start=0, range_end=100)]
                )
                
                chart_path = output_dir / 'pyecharts_kline_style.html'
                kline_chart.render(str(chart_path))
                charts.append(chart_path.name)
                print(f"  [Pyecharts] K-line style chart saved: {chart_path.name}")
    except Exception as e:
        print(f"  [Pyecharts] Failed to generate K-line chart: {e}")
    
    return charts

    # 1. Professional Bar Chart
    if len(numeric_cols) > 0:
        col = numeric_cols[0]
        bins = pd.cut(df[col].dropna(), bins=12)
        bin_counts = bins.value_counts().sort_index()
        
        bar = (
            Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS, width="1000px", height="500px"))
            .add_xaxis([f"{interval.left:.1f}-{interval.right:.1f}" for interval in bin_counts.index])
            .add_yaxis(f"{col} Distribution", bin_counts.values.tolist())
            .set_global_opts(
                title_opts=opts.TitleOpts(title=f"Pyecharts - {col} Distribution Analysis", pos_left="center"),
                xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=-30)),
                toolbox_opts=opts.ToolboxOpts(is_show=True),
                datazoom_opts=[opts.DataZoomOpts()],
            )
        )
        chart_path = output_dir / 'pyecharts_bar_chart.html'
        bar.render(str(chart_path))
        charts.append(chart_path.name)
        print(f"  [Pyecharts] Bar chart saved: {chart_path.name}")

    # 2. Multi-dimensional Radar Chart
    if len(numeric_cols) >= 3:
        radar_cols = numeric_cols[:min(len(numeric_cols), 5)]
        stats_data = []
        categories = ['Min', '25%', 'Median', '75%', 'Max', 'Mean']
        
        for col in radar_cols:
            stats = df[col].describe()
            stats_data.append([
                stats['min'], stats['25%'], stats['50%'], stats['75%'], stats['max'], stats['mean']
            ])
        
        radar = Radar(init_opts=opts.InitOpts(width="800px", height="600px", theme=ThemeType.SHINE))
        radar.add_schema(schema=[opts.RadarIndicatorItem(name=cat) for cat in categories])
        
        for i, col in enumerate(radar_cols):
            radar.add(series_name=col, data=[stats_data[i]], areastyle_opts=opts.AreaStyleOpts(opacity=0.3))
        
        radar.set_global_opts(
            title_opts=opts.TitleOpts(title="Pyecharts - Multi-dimensional Radar Analysis"),
            legend_opts=opts.LegendOpts(pos_top="40")
        )
        chart_path = output_dir / 'pyecharts_radar_chart.html'
        radar.render(str(chart_path))
        charts.append(chart_path.name)
        print(f"  [Pyecharts] Radar chart saved: {chart_path.name}")

    # 3. Gauge Chart
    if len(numeric_cols) > 0:
        col = numeric_cols[0]
        avg_value = df[col].mean()
        max_value = df[col].max()
        
        gauge = (
            Gauge(init_opts=opts.InitOpts(width="600px", height="500px", theme=ThemeType.DARK))
            .add(
                series_name=f"{col} Average",
                data_pair=[(f"{col} Mean", round(avg_value / max_value * 100, 1) if max_value > 0 else 0)],
                radius="75%"
            )
            .set_global_opts(title_opts=opts.TitleOpts(title=f"Pyecharts - {col} Performance Gauge"))
        )
        chart_path = output_dir / 'pyecharts_gauge.html'
        gauge.render(str(chart_path))
        charts.append(chart_path.name)
        print(f"  [Pyecharts] Gauge chart saved: {chart_path.name}")

    return charts