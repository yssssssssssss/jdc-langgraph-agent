import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from typing import List
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
warnings.filterwarnings('ignore')

def generate_plotly_charts(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str], output_dir: Path) -> List[str]:
    """
    Generates a set of interactive charts using Plotly.

    Args:
        df (pd.DataFrame): The input DataFrame.
        numeric_cols (List[str]): A list of numeric column names for analysis.
        output_dir (Path): The directory to save the generated charts.

    Returns:
        List[str]: A list of filenames for the generated charts.
    """
    print("[Plotly] Generating interactive charts...")
    charts = []

    if not numeric_cols:
        print("⚠️ [Plotly] No numeric columns available, skipping chart generation.")
        return charts

def generate_plotly_trend_charts(df: pd.DataFrame, numeric_cols: List[str], output_dir: Path) -> List[str]:
    """
    生成趋势分析图表 (Plotly)
    """
    print("[Plotly] Generating trend analysis charts...")
    charts = []
    
    if not numeric_cols:
        print("[Plotly] No numeric columns available for trend analysis.")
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
    trend_cols = numeric_cols[:3]
    
    for col in trend_cols:
        if col not in processed_df.columns:
            continue
            
        data = processed_df[col].dropna()
        if len(data) < 5:
            continue
        
        # 1. 交互式折线图 + 移动平均
        try:
            fig = go.Figure()
            
            # 原始数据
            fig.add_trace(go.Scatter(
                x=data.index,
                y=data.values,
                mode='lines',
                name='原始数据',
                line=dict(color='#2E86AB', width=2)
            ))
            
            # 移动平均
            if len(data) > 7:
                ma7 = data.rolling(window=7).mean()
                fig.add_trace(go.Scatter(
                    x=ma7.index,
                    y=ma7.values,
                    mode='lines',
                    name='7期移动平均',
                    line=dict(color='#A23B72', width=2)
                ))
            
            if len(data) > 30:
                ma30 = data.rolling(window=30).mean()
                fig.add_trace(go.Scatter(
                    x=ma30.index,
                    y=ma30.values,
                    mode='lines',
                    name='30期移动平均',
                    line=dict(color='#F18F01', width=2)
                ))
            
            fig.update_layout(
                title=f'{col} - 趋势分析 (Plotly)',
                xaxis_title='时间/索引',
                yaxis_title=col,
                template='plotly_white',
                width=900,
                height=500
            )
            
            chart_path = output_dir / f'plotly_trend_{col}.html'
            fig.write_html(chart_path, include_plotlyjs='cdn')
            charts.append(chart_path.name)
            print(f"  [Plotly] Trend chart saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Plotly] Failed to generate trend chart for {col}: {e}")
        
        # 2. 面积图 + 趋势线
        try:
            fig = go.Figure()
            
            # 面积图
            fig.add_trace(go.Scatter(
                x=data.index,
                y=data.values,
                fill='tozeroy',
                mode='lines',
                name=col,
                line=dict(color='#2E86AB', width=2),
                fillcolor='rgba(46, 134, 171, 0.3)'
            ))
            
            # 趋势线
            x_numeric = np.arange(len(data))
            z = np.polyfit(x_numeric, data.values, 1)
            p = np.poly1d(z)
            trend_line = p(x_numeric)
            
            fig.add_trace(go.Scatter(
                x=data.index,
                y=trend_line,
                mode='lines',
                name=f'线性趋势 (斜率={z[0]:.4f})',
                line=dict(color='red', width=2, dash='dash')
            ))
            
            fig.update_layout(
                title=f'{col} - 面积图 + 趋势线 (Plotly)',
                xaxis_title='时间/索引',
                yaxis_title=col,
                template='plotly_white',
                width=900,
                height=500
            )
            
            chart_path = output_dir / f'plotly_area_trend_{col}.html'
            fig.write_html(chart_path, include_plotlyjs='cdn')
            charts.append(chart_path.name)
            print(f"  [Plotly] Area trend chart saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Plotly] Failed to generate area trend chart for {col}: {e}")
        
        # 3. 季节性分解 (如果数据足够长)
        try:
            if len(data) >= 24:
                period = min(12, len(data) // 2)
                decomposition = seasonal_decompose(data, model='additive', period=period)
                
                fig = make_subplots(
                    rows=4, cols=1,
                    subplot_titles=['原始数据', '趋势', '季节性', '残差'],
                    vertical_spacing=0.08
                )
                
                # 原始数据
                fig.add_trace(go.Scatter(
                    x=decomposition.observed.index,
                    y=decomposition.observed.values,
                    mode='lines',
                    name='原始数据',
                    line=dict(color='#2E86AB')
                ), row=1, col=1)
                
                # 趋势
                fig.add_trace(go.Scatter(
                    x=decomposition.trend.index,
                    y=decomposition.trend.values,
                    mode='lines',
                    name='趋势',
                    line=dict(color='#A23B72')
                ), row=2, col=1)
                
                # 季节性
                fig.add_trace(go.Scatter(
                    x=decomposition.seasonal.index,
                    y=decomposition.seasonal.values,
                    mode='lines',
                    name='季节性',
                    line=dict(color='#F18F01')
                ), row=3, col=1)
                
                # 残差
                fig.add_trace(go.Scatter(
                    x=decomposition.resid.index,
                    y=decomposition.resid.values,
                    mode='lines',
                    name='残差',
                    line=dict(color='#C73E1D')
                ), row=4, col=1)
                
                fig.update_layout(
                    title=f'{col} - 季节性分解分析 (Plotly)',
                    height=800,
                    showlegend=False,
                    template='plotly_white'
                )
                
                chart_path = output_dir / f'plotly_seasonal_{col}.html'
                fig.write_html(chart_path, include_plotlyjs='cdn')
                charts.append(chart_path.name)
                print(f"  [Plotly] Seasonal decomposition saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Plotly] Failed to generate seasonal decomposition for {col}: {e}")
    
    return charts

    # 1. 3D Scatter Plot
    if len(numeric_cols) >= 3:
        fig = px.scatter_3d(
            df.sample(min(2000, len(df))),  # Sample to improve performance
            x=numeric_cols[0], 
            y=numeric_cols[1], 
            z=numeric_cols[2],
            color=numeric_cols[0],
            title=f'Plotly - 3D Interactive Scatter Plot',
            labels={col: col.replace('_', ' ').title() for col in numeric_cols[:3]}
        )
        fig.update_layout(
            scene=dict(
                xaxis_title=numeric_cols[0],
                yaxis_title=numeric_cols[1],
                zaxis_title=numeric_cols[2]
            ),
            width=900, height=650,
            margin=dict(l=0, r=0, b=0, t=40)
        )
        
        chart_path = output_dir / 'plotly_3d_scatter.html'
        fig.write_html(chart_path, include_plotlyjs='cdn')
        charts.append(chart_path.name)
        print(f"  [Plotly] 3D scatter plot saved: {chart_path.name}")

    # 2. Interactive Correlation Heatmap
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.round(2).values,
            texttemplate="%{text}",
            hoverongaps=False,
            hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
        ))
        fig.update_layout(
            title='Plotly - Interactive Correlation Heatmap',
            width=800, height=700,
            xaxis_title='Variables', yaxis_title='Variables'
        )
        
        chart_path = output_dir / 'plotly_correlation_heatmap.html'
        fig.write_html(chart_path, include_plotlyjs='cdn')
        charts.append(chart_path.name)
        print(f"  [Plotly] Interactive heatmap saved: {chart_path.name}")

    # 3. Dynamic Bubble Chart
    if len(numeric_cols) >= 3:
        fig = px.scatter(
            df.sample(min(1000, len(df))),
            x=numeric_cols[0],
            y=numeric_cols[1], 
            size=numeric_cols[2],
            color=numeric_cols[0],
            hover_data=numeric_cols[:4],
            title="Plotly - Dynamic Bubble Chart",
            size_max=60
        )
        fig.update_layout(width=900, height=600, hovermode='closest')
        
        chart_path = output_dir / 'plotly_bubble_chart.html'
        fig.write_html(chart_path, include_plotlyjs='cdn')
        charts.append(chart_path.name)
        print(f"  [Plotly] Dynamic bubble chart saved: {chart_path.name}")

    return charts