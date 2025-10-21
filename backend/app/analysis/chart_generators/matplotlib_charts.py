import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

# Ensure Chinese characters are displayed correctly
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def generate_matplotlib_charts(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str], output_dir: Path) -> List[str]:
    """
    Generates a set of basic statistical charts using Matplotlib.

    Args:
        df (pd.DataFrame): The input DataFrame.
        numeric_cols (List[str]): A list of numeric column names for analysis.
        categorical_cols (List[str]): A list of categorical column names for analysis.
        output_dir (Path): The directory to save the generated charts.

    Returns:
        List[str]: A list of filenames for the generated charts.
    """
    print("[Matplotlib] Generating basic statistical charts...")
    charts = []
    
    if not numeric_cols:
        print("[Matplotlib] No numeric columns available, skipping chart generation.")
        return charts

    # 1. Classic Histogram Grid
    if len(numeric_cols) > 0:
        n_cols = min(len(numeric_cols), 6)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols[:6]):
            if i < len(axes):
                axes[i].hist(df[col].dropna(), bins=50, alpha=0.7, 
                           color=plt.get_cmap('Set3')(i), edgecolor='black', linewidth=0.5)
                axes[i].set_title(f'{col} Distribution', fontsize=12, fontweight='bold')
                axes[i].set_xlabel(col, fontsize=10)
                axes[i].set_ylabel('Frequency', fontsize=10)
                axes[i].grid(True, alpha=0.3)
                axes[i].axvline(df[col].mean(), color='red', linestyle='--', 
                              label=f'Mean: {df[col].mean():.2f}')
                axes[i].legend()
        
        for i in range(n_cols, len(axes)):
            axes[i].set_visible(False)
            
        plt.suptitle('Matplotlib - Data Distribution Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        chart_path = output_dir / 'matplotlib_distributions.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        charts.append(chart_path.name)
        print(f"  [Matplotlib] Distribution chart saved: {chart_path.name}")

    # 2. Professional Scatter Plot Matrix (if enough columns)
    if len(numeric_cols) >= 2:
        # Limit to a max of 5x5 matrix to avoid overly large plots
        scatter_cols = numeric_cols[:min(len(numeric_cols), 5)]
        fig, axes = plt.subplots(len(scatter_cols), len(scatter_cols), figsize=(15, 15))
        
        # Handle case of single numeric column for scatter matrix
        if len(scatter_cols) == 1:
            axes.hist(df[scatter_cols[0]].dropna(), bins=30)
            axes.set_title(scatter_cols[0])
        else:
            for i, col1 in enumerate(scatter_cols):
                for j, col2 in enumerate(scatter_cols):
                    ax = axes[i, j]
                    if i == j:
                        ax.hist(df[col1].dropna(), bins=30, alpha=0.7, 
                                  color=plt.get_cmap('viridis')(i/len(scatter_cols)))
                        ax.set_title(col1, fontsize=10)
                    else:
                        ax.scatter(df[col2], df[col1], alpha=0.5, s=10,
                                     color=plt.get_cmap('plasma')(i/len(scatter_cols)))
                    
                    # Hide ticks and labels for inner plots
                    if i < len(scatter_cols) - 1: ax.set_xticklabels([])
                    if j > 0: ax.set_yticklabels([])

        plt.suptitle('Matplotlib - Variable Relationship Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        chart_path = output_dir / 'matplotlib_scatter_matrix.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        charts.append(chart_path.name)
        print(f"  [Matplotlib] Scatter matrix saved: {chart_path.name}")
    
    return charts

def generate_matplotlib_trend_charts(df: pd.DataFrame, numeric_cols: List[str], output_dir: Path) -> List[str]:
    """
    生成趋势分析图表 (Matplotlib)
    """
    print("[Matplotlib] Generating trend analysis charts...")
    charts = []
    
    if not numeric_cols:
        print("[Matplotlib] No numeric columns available for trend analysis.")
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
        
        # 1. 折线图 + 移动平均
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # 折线图
            ax1.plot(data.index, data.values, linewidth=2, color='#2E86AB', label='原始数据')
            
            # 移动平均
            if len(data) > 7:
                ma7 = data.rolling(window=7).mean()
                ax1.plot(ma7.index, ma7.values, linewidth=2, color='#A23B72', label='7期移动平均')
            
            if len(data) > 30:
                ma30 = data.rolling(window=30).mean()
                ax1.plot(ma30.index, ma30.values, linewidth=2, color='#F18F01', label='30期移动平均')
            
            ax1.set_title(f'{col} - 趋势分析 (折线图 + 移动平均)', fontsize=14, fontweight='bold')
            ax1.set_ylabel(col)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 趋势线
            x_numeric = np.arange(len(data))
            ax2.scatter(x_numeric, data.values, alpha=0.6, color='lightblue', s=30)
            
            # 线性趋势
            z = np.polyfit(x_numeric, data.values, 1)
            p = np.poly1d(z)
            ax2.plot(x_numeric, p(x_numeric), "r--", linewidth=2, label=f'线性趋势 (斜率={z[0]:.4f})')
            
            # 多项式趋势
            if len(data) > 10:
                z2 = np.polyfit(x_numeric, data.values, 2)
                p2 = np.poly1d(z2)
                ax2.plot(x_numeric, p2(x_numeric), "g-", linewidth=2, label='二次多项式趋势')
            
            ax2.set_title(f'{col} - 趋势线分析', fontsize=14, fontweight='bold')
            ax2.set_xlabel('时间/索引')
            ax2.set_ylabel(col)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            chart_path = output_dir / f'matplotlib_trend_{col}.png'
            plt.savefig(chart_path, dpi=150, bbox_inches='tight')
            plt.close()
            charts.append(chart_path.name)
            print(f"  [Matplotlib] Trend chart saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Matplotlib] Failed to generate trend chart for {col}: {e}")
        
        # 2. 季节性分解 (如果数据足够长)
        try:
            if len(data) >= 24:
                period = min(12, len(data) // 2)
                decomposition = seasonal_decompose(data, model='additive', period=period)
                
                fig, axes = plt.subplots(4, 1, figsize=(12, 12))
                decomposition.observed.plot(ax=axes[0], title=f'{col} - 原始数据')
                decomposition.trend.plot(ax=axes[1], title='趋势')
                decomposition.seasonal.plot(ax=axes[2], title='季节性')
                decomposition.resid.plot(ax=axes[3], title='残差')
                
                plt.suptitle(f'{col} - 季节性分解分析', fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                chart_path = output_dir / f'matplotlib_seasonal_{col}.png'
                plt.savefig(chart_path, dpi=150, bbox_inches='tight')
                plt.close()
                charts.append(chart_path.name)
                print(f"  [Matplotlib] Seasonal decomposition saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Matplotlib] Failed to generate seasonal decomposition for {col}: {e}")
        
        # 3. 自相关分析
        try:
            diff_data = data.diff().dropna()
            if len(diff_data) >= 10:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
                
                # ACF
                plot_acf(diff_data, ax=ax1, lags=min(20, len(diff_data)//4))
                ax1.set_title(f'{col} - 自相关函数 (ACF)')
                
                # PACF
                plot_pacf(diff_data, ax=ax2, lags=min(20, len(diff_data)//4))
                ax2.set_title(f'{col} - 部分自相关函数 (PACF)')
                
                plt.suptitle(f'{col} - 相关性分析', fontsize=14, fontweight='bold')
                plt.tight_layout()
                
                chart_path = output_dir / f'matplotlib_correlation_{col}.png'
                plt.savefig(chart_path, dpi=150, bbox_inches='tight')
                plt.close()
                charts.append(chart_path.name)
                print(f"  [Matplotlib] Correlation analysis saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Matplotlib] Failed to generate correlation analysis for {col}: {e}")
    
    return charts