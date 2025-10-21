import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings

# Ensure Chinese characters are displayed correctly
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def generate_seaborn_charts(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str], output_dir: Path) -> List[str]:
    """
    Generates a set of advanced statistical charts using Seaborn.

    Args:
        df (pd.DataFrame): The input DataFrame.
        numeric_cols (List[str]): A list of numeric column names for analysis.
        output_dir (Path): The directory to save the generated charts.

    Returns:
        List[str]: A list of filenames for the generated charts.
    """
    print("[Seaborn] Generating statistical analysis charts...")
    charts = []

    if not numeric_cols:
        print("⚠️ [Seaborn] No numeric columns available, skipping chart generation.")
        return charts

def generate_seaborn_trend_charts(df: pd.DataFrame, numeric_cols: List[str], output_dir: Path) -> List[str]:
    """
    生成趋势分析图表 (Seaborn)
    """
    print("[Seaborn] Generating trend analysis charts...")
    charts = []
    
    if not numeric_cols:
        print("[Seaborn] No numeric columns available for trend analysis.")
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
        
        # 1. Seaborn风格的时间序列图
        try:
            plt.figure(figsize=(14, 8))
            
            # 原始数据
            sns.lineplot(x=data.index, y=data.values, label='原始数据', linewidth=2, color='#2E86AB')
            
            # 移动平均
            if len(data) > 7:
                ma7 = data.rolling(window=7).mean()
                sns.lineplot(x=ma7.index, y=ma7.values, label='7期移动平均', linewidth=2, color='#A23B72')
            
            if len(data) > 30:
                ma30 = data.rolling(window=30).mean()
                sns.lineplot(x=ma30.index, y=ma30.values, label='30期移动平均', linewidth=2, color='#F18F01')
            
            # 趋势线
            x_numeric = np.arange(len(data))
            z = np.polyfit(x_numeric, data.values, 1)
            p = np.poly1d(z)
            trend_line = p(x_numeric)
            sns.lineplot(x=data.index, y=trend_line, label=f'线性趋势 (斜率={z[0]:.4f})', 
                        linewidth=2, color='red', linestyle='--')
            
            plt.title(f'{col} - 趋势分析 (Seaborn)', fontsize=16, fontweight='bold', pad=20)
            plt.xlabel('时间/索引', fontsize=12)
            plt.ylabel(col, fontsize=12)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            chart_path = output_dir / f'seaborn_trend_{col}.png'
            plt.savefig(chart_path, dpi=150, bbox_inches='tight')
            plt.close()
            charts.append(chart_path.name)
            print(f"  [Seaborn] Trend chart saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Seaborn] Failed to generate trend chart for {col}: {e}")
        
        # 2. 分布与趋势组合图
        try:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 时间序列图
            sns.lineplot(x=data.index, y=data.values, ax=axes[0, 0], color='#2E86AB')
            axes[0, 0].set_title(f'{col} - 时间序列', fontweight='bold')
            axes[0, 0].grid(True, alpha=0.3)
            
            # 分布图
            sns.histplot(data.values, kde=True, ax=axes[0, 1], color='#A23B72')
            axes[0, 1].set_title(f'{col} - 数值分布', fontweight='bold')
            
            # 滞后散点图
            if len(data) > 1:
                lag_data = pd.DataFrame({
                    'current': data.values[1:],
                    'lag1': data.values[:-1]
                })
                sns.scatterplot(data=lag_data, x='lag1', y='current', ax=axes[1, 0], 
                              color='#F18F01', alpha=0.6)
                axes[1, 0].set_title(f'{col} - 滞后1期散点图', fontweight='bold')
            
            # 箱线图 (按时间段分组)
            if len(data) > 20:
                # 将数据分成5个时间段
                n_groups = min(5, len(data) // 4)
                group_size = len(data) // n_groups
                groups = []
                values = []
                for i in range(n_groups):
                    start_idx = i * group_size
                    end_idx = (i + 1) * group_size if i < n_groups - 1 else len(data)
                    group_data = data.iloc[start_idx:end_idx]
                    groups.extend([f'时段{i+1}'] * len(group_data))
                    values.extend(group_data.values)
                
                box_df = pd.DataFrame({'时段': groups, col: values})
                sns.boxplot(data=box_df, x='时段', y=col, ax=axes[1, 1], palette='viridis')
                axes[1, 1].set_title(f'{col} - 时段箱线图', fontweight='bold')
            
            plt.suptitle(f'{col} - 综合趋势分析 (Seaborn)', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            chart_path = output_dir / f'seaborn_comprehensive_{col}.png'
            plt.savefig(chart_path, dpi=150, bbox_inches='tight')
            plt.close()
            charts.append(chart_path.name)
            print(f"  [Seaborn] Comprehensive chart saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Seaborn] Failed to generate comprehensive chart for {col}: {e}")
        
        # 3. 自相关和偏自相关图
        try:
            # 检查数据是否平稳
            diff_data = data.diff().dropna()
            if len(diff_data) > 10:
                fig, axes = plt.subplots(2, 2, figsize=(16, 10))
                
                # 原始数据ACF
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    plot_acf(data.dropna(), ax=axes[0, 0], lags=min(20, len(data)//4), 
                            title=f'{col} - 自相关函数 (ACF)')
                
                # 原始数据PACF
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    plot_pacf(data.dropna(), ax=axes[0, 1], lags=min(20, len(data)//4), 
                             title=f'{col} - 偏自相关函数 (PACF)')
                
                # 差分数据ACF
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    plot_acf(diff_data, ax=axes[1, 0], lags=min(20, len(diff_data)//4), 
                            title=f'{col} - 差分后ACF')
                
                # 差分数据PACF
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    plot_pacf(diff_data, ax=axes[1, 1], lags=min(20, len(diff_data)//4), 
                             title=f'{col} - 差分后PACF')
                
                plt.suptitle(f'{col} - 相关性分析 (Seaborn)', fontsize=16, fontweight='bold')
                plt.tight_layout()
                
                chart_path = output_dir / f'seaborn_correlation_analysis_{col}.png'
                plt.savefig(chart_path, dpi=150, bbox_inches='tight')
                plt.close()
                charts.append(chart_path.name)
                print(f"  [Seaborn] Correlation analysis saved: {chart_path.name}")
        except Exception as e:
            print(f"  [Seaborn] Failed to generate correlation analysis for {col}: {e}")
    
    return charts

    # 1. Advanced Correlation Heatmap
    if len(numeric_cols) > 1:
        plt.figure(figsize=(14, 12))
        corr_matrix = df[numeric_cols].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        
        sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0,
                   square=True, annot=True, fmt='.2f', 
                   cbar_kws={"shrink": .8}, linewidths=0.5)
        
        plt.title('Seaborn - Correlation Analysis Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        chart_path = output_dir / 'seaborn_correlation_heatmap.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        charts.append(chart_path.name)
        print(f"  [Seaborn] Correlation heatmap saved: {chart_path.name}")

    # 2. Standardized Boxplots for Outlier Detection
    if len(numeric_cols) > 0:
        plt.figure(figsize=(16, 10))
        # Normalize data for better comparison across different scales
        df_normalized = df[numeric_cols].apply(lambda x: (x - x.mean()) / x.std())
        
        sns.boxplot(data=df_normalized, palette="Set2")
        plt.title('Seaborn - Standardized Boxplot Analysis', fontsize=16, fontweight='bold')
        plt.xlabel('Variables', fontsize=12)
        plt.ylabel('Standardized Value', fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        chart_path = output_dir / 'seaborn_boxplots.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        charts.append(chart_path.name)
        print(f"  [Seaborn] Boxplots saved: {chart_path.name}")

    # 3. Pair Plot for quick overview
    if len(numeric_cols) >= 2:
        pair_cols = numeric_cols[:min(len(numeric_cols), 5)] # Limit to 5 variables
        pair_plot = sns.pairplot(df[pair_cols].dropna(), diag_kind='kde', plot_kws={'alpha': 0.6})
        pair_plot.fig.suptitle('Seaborn - Pair Plot Analysis', y=1.02, fontsize=16, fontweight='bold')
        
        chart_path = output_dir / 'seaborn_pairplot.png'
        pair_plot.savefig(chart_path, dpi=150)
        plt.close()
        charts.append(chart_path.name)
        print(f"  [Seaborn] Pair plot saved: {chart_path.name}")

    return charts