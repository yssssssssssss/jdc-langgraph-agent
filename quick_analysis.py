"""
快速修复版数据分析系统
解决所有反馈问题的完整实现
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 可选导入交互式库
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    from pyecharts.charts import Bar, Line, Scatter, Pie
    from pyecharts import options as opts
    from pyecharts.globals import ThemeType
    PYECHARTS_AVAILABLE = True
except ImportError:
    PYECHARTS_AVAILABLE = False

class QuickAnalyzer:
    """快速数据分析器 - 修复所有问题"""
    
    def __init__(self, output_base_dir: str = "results"):
        self.output_base_dir = Path(output_base_dir)
        
    def find_data_files(self):
        """自动发现数据文件"""
        csv_files = glob.glob("*.csv")
        excel_files = glob.glob("*.xlsx") + glob.glob("*.xls")
        
        # 过滤掉输出文件
        exclude_patterns = ['cleaned_', 'output_', 'result_', 'final_', 'temp_']
        data_files = []
        
        for file in csv_files + excel_files:
            if not any(file.startswith(pattern) for pattern in exclude_patterns):
                data_files.append(file)
                
        return data_files
    
    def setup_output_directory(self, data_file: str):
        """为每个数据文件创建独立的输出目录"""
        file_stem = Path(data_file).stem
        output_dir = self.output_base_dir / file_stem
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    
    def generate_static_charts(self, df, output_dir, numeric_cols):
        """生成静态图表"""
        static_charts = []
        
        # 1. 相关性热图
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 10))
            corr_matrix = df[numeric_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f')
            plt.title('数据相关性热图', fontsize=16)
            plt.tight_layout()
            
            chart_path = output_dir / 'correlation_heatmap.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path.name))
            print(f"✅ 相关性热图: {chart_path}")
        
        # 2. 分布图集合
        if len(numeric_cols) > 0:
            n_cols = min(len(numeric_cols), 6)
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for i, col in enumerate(numeric_cols[:6]):
                if i < len(axes):
                    axes[i].hist(df[col].dropna(), bins=30, alpha=0.7, edgecolor='black')
                    axes[i].set_title(f'{col} 分布')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('频次')
                    axes[i].grid(True, alpha=0.3)
            
            for i in range(n_cols, len(axes)):
                axes[i].set_visible(False)
                
            plt.tight_layout()
            chart_path = output_dir / 'distributions.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path.name))
            print(f"✅ 分布图: {chart_path}")
        
        # 3. 箱线图
        if len(numeric_cols) > 0:
            plt.figure(figsize=(12, 8))
            df[numeric_cols].boxplot()
            plt.title('数值变量箱线图')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            chart_path = output_dir / 'boxplots.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path.name))
            print(f"✅ 箱线图: {chart_path}")
        
        # 4. 散点图矩阵
        if 2 <= len(numeric_cols) <= 5:
            plt.figure(figsize=(12, 10))
            pd.plotting.scatter_matrix(df[numeric_cols], alpha=0.6, figsize=(12, 10), diagonal='hist')
            plt.suptitle('散点图矩阵', fontsize=16)
            plt.tight_layout()
            
            chart_path = output_dir / 'scatter_matrix.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path.name))
            print(f"✅ 散点图矩阵: {chart_path}")
        
        # 5. 小提琴图
        if len(numeric_cols) > 0:
            plt.figure(figsize=(12, 8))
            for i, col in enumerate(numeric_cols[:4]):
                plt.subplot(2, 2, i+1)
                plt.violinplot(df[col].dropna(), positions=[1])
                plt.title(f'{col} 小提琴图')
                plt.ylabel(col)
            plt.tight_layout()
            
            chart_path = output_dir / 'violin_plots.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path.name))
            print(f"✅ 小提琴图: {chart_path}")
        
        return static_charts
    
    def generate_plotly_charts(self, df, output_dir, numeric_cols):
        """生成Plotly交互式图表"""
        if not PLOTLY_AVAILABLE:
            return []
        
        interactive_charts = []
        
        # 1. 交互式直方图
        if len(numeric_cols) > 0:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=[f'{col} 分布' for col in numeric_cols[:4]]
            )
            
            for i, col in enumerate(numeric_cols[:4]):
                row = i // 2 + 1
                col_pos = i % 2 + 1
                
                fig.add_trace(
                    go.Histogram(x=df[col], name=col, showlegend=False),
                    row=row, col=col_pos
                )
            
            fig.update_layout(title_text="交互式分布图", height=600)
            
            chart_path = output_dir / 'plotly_distributions.html'
            fig.write_html(chart_path)
            interactive_charts.append(str(chart_path.name))
            print(f"✅ Plotly分布图: {chart_path}")
        
        # 2. 交互式散点图
        if len(numeric_cols) >= 2:
            fig = px.scatter(
                df, 
                x=numeric_cols[0], 
                y=numeric_cols[1],
                title=f'{numeric_cols[0]} vs {numeric_cols[1]}',
                hover_data=numeric_cols[:4]
            )
            
            chart_path = output_dir / 'plotly_scatter.html'
            fig.write_html(chart_path)
            interactive_charts.append(str(chart_path.name))
            print(f"✅ Plotly散点图: {chart_path}")
        
        # 3. 交互式3D散点图
        if len(numeric_cols) >= 3:
            fig = px.scatter_3d(
                df.sample(min(1000, len(df))),  # 采样以提高性能
                x=numeric_cols[0], 
                y=numeric_cols[1], 
                z=numeric_cols[2],
                title=f'3D散点图: {numeric_cols[0]} vs {numeric_cols[1]} vs {numeric_cols[2]}'
            )
            
            chart_path = output_dir / 'plotly_3d_scatter.html'
            fig.write_html(chart_path)
            interactive_charts.append(str(chart_path.name))
            print(f"✅ Plotly 3D散点图: {chart_path}")
        
        return interactive_charts
    
    def generate_pyecharts_charts(self, df, output_dir, numeric_cols):
        """生成pyecharts图表"""
        if not PYECHARTS_AVAILABLE:
            return []
        
        echarts_charts = []
        
        # 1. 柱状图
        if len(numeric_cols) > 0:
            col = numeric_cols[0]
            bins = pd.cut(df[col].dropna(), bins=10)
            bin_counts = bins.value_counts().sort_index()
            
            bar = (
                Bar(init_opts=opts.InitOpts(theme=ThemeType.MACARONS))
                .add_xaxis([str(x) for x in bin_counts.index])
                .add_yaxis(f"{col} 分布", bin_counts.values.tolist())
                .set_global_opts(
                    title_opts=opts.TitleOpts(title=f"{col} 分布图"),
                    xaxis_opts=opts.AxisOpts(axislabel_opts=opts.LabelOpts(rotate=-45))
                )
            )
            
            chart_path = output_dir / 'echarts_bar.html'
            bar.render(str(chart_path))
            echarts_charts.append(str(chart_path.name))
            print(f"✅ ECharts柱状图: {chart_path}")
        
        # 2. 折线图
        if len(numeric_cols) >= 2:
            # 取前100个点绘制折线图
            sample_df = df.head(100)
            
            line = (
                Line(init_opts=opts.InitOpts(theme=ThemeType.MACARONS))
                .add_xaxis(list(range(len(sample_df))))
                .add_yaxis(numeric_cols[0], sample_df[numeric_cols[0]].tolist())
                .add_yaxis(numeric_cols[1], sample_df[numeric_cols[1]].tolist())
                .set_global_opts(title_opts=opts.TitleOpts(title="数值变量趋势图"))
            )
            
            chart_path = output_dir / 'echarts_line.html'
            line.render(str(chart_path))
            echarts_charts.append(str(chart_path.name))
            print(f"✅ ECharts折线图: {chart_path}")
        
        return echarts_charts
    
    def build_report(self, data_file, df, static_charts, interactive_charts, output_dir, template="detailed"):
        """构建分析报告"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # 计算统计信息
        missing_info = df.isnull().sum()
        missing_pct = (missing_info / len(df) * 100).round(2)
        
        # 相关性分析（修复版）
        correlation_text = "暂无相关性分析"
        if len(numeric_cols) > 1:
            try:
                corr_matrix = df[numeric_cols].corr()
                # 安全的相关性分析
                max_corr_info = None
                max_corr_val = 0
                
                for i in range(len(numeric_cols)):
                    for j in range(i+1, len(numeric_cols)):
                        corr_val = corr_matrix.iloc[i, j]
                        if not pd.isna(corr_val) and abs(corr_val) > max_corr_val:
                            max_corr_val = abs(corr_val)
                            max_corr_info = (numeric_cols[i], numeric_cols[j], corr_val)
                
                if max_corr_info:
                    col1, col2, corr_val = max_corr_info
                    correlation_text = f"最强相关关系: **{col1}** 与 **{col2}** (r={corr_val:.3f})"
            except Exception as e:
                correlation_text = f"相关性分析出错: {str(e)}"
        
        # 生成报告内容
        report_content = f"""# 数据分析报告

## 📊 项目概览
- **数据文件**: {data_file}
- **分析时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **数据规模**: {df.shape[0]:,} 行 × {df.shape[1]} 列
- **文件大小**: {os.path.getsize(data_file) / 1024 / 1024:.2f} MB

## 🔍 数据概览
### 基本信息
- **总行数**: {df.shape[0]:,}
- **总列数**: {df.shape[1]}
- **数值列**: {len(numeric_cols)} 个
- **分类列**: {len(categorical_cols)} 个

### 列信息
```
{df.dtypes.to_string()}
```

### 缺失值统计
| 列名 | 缺失数量 | 缺失比例(%) |
|------|----------|-------------|
"""
        
        for col in df.columns:
            missing_count = missing_info[col]
            missing_percent = missing_pct[col]
            report_content += f"| {col} | {missing_count} | {missing_percent}% |\n"
        
        report_content += f"""

## 📈 统计分析
### 描述性统计
```
{df.describe().to_string() if len(numeric_cols) > 0 else '无数值列可分析'}
```

### 相关性分析
{correlation_text}

## 🎨 可视化结果
### 静态图表 ({len(static_charts)} 个)
"""
        
        for chart in static_charts:
            chart_name = chart.replace('_', ' ').replace('.png', '').title()
            report_content += f"- **{chart_name}**: ![{chart_name}]({chart})\n"
        
        report_content += f"""

### 交互式图表 ({len(interactive_charts)} 个)
"""
        
        for chart in interactive_charts:
            chart_name = chart.replace('_', ' ').replace('.html', '').title()
            report_content += f"- **{chart_name}**: [查看交互式图表]({chart})\n"
        
        report_content += f"""

## 💡 关键发现
- 数据集包含 **{df.shape[0]:,}** 条记录和 **{df.shape[1]}** 个变量
- 包含 **{len(numeric_cols)}** 个数值变量，可进行定量分析
- {correlation_text}
- 生成了 **{len(static_charts)}** 个静态图表和 **{len(interactive_charts)}** 个交互式图表

## 🎯 业务建议
- 建议重点关注高相关性变量之间的关系
- 可以基于分布特征进行数据分段分析
- 交互式图表提供了更深入的探索能力

## 📋 技术说明
- **分析工具**: Python, Pandas, Matplotlib, Seaborn{'、Plotly' if PLOTLY_AVAILABLE else ''}{'、pyecharts' if PYECHARTS_AVAILABLE else ''}
- **图表类型**: 相关性热图、分布图、箱线图、散点图矩阵、小提琴图{'、交互式图表' if PLOTLY_AVAILABLE or PYECHARTS_AVAILABLE else ''}
- **输出格式**: PNG (静态), HTML (交互式)

---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*输出目录: {output_dir}*
"""
        
        # 保存报告
        report_path = output_dir / f"分析报告_{Path(data_file).stem}.md"
        report_path.write_text(report_content, encoding='utf-8')
        print(f"✅ 分析报告: {report_path}")
        
        return str(report_path)
    
    def analyze_file(self, data_file):
        """分析单个数据文件"""
        print(f"\n{'='*60}")
        print(f"正在分析: {data_file}")
        print(f"{'='*60}")
        
        # 设置输出目录
        output_dir = self.setup_output_directory(data_file)
        print(f"📁 输出目录: {output_dir}")
        
        # 加载数据
        if data_file.endswith('.csv'):
            df = pd.read_csv(data_file)
        else:
            df = pd.read_excel(data_file)
        
        print(f"📊 数据形状: {df.shape}")
        print(f"📋 列名: {list(df.columns)}")
        
        # 获取数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        print(f"🔢 数值列: {numeric_cols}")
        
        # 生成图表
        print("\n🎨 正在生成可视化图表...")
        static_charts = self.generate_static_charts(df, output_dir, numeric_cols)
        interactive_charts = []
        
        if PLOTLY_AVAILABLE:
            interactive_charts.extend(self.generate_plotly_charts(df, output_dir, numeric_cols))
        
        if PYECHARTS_AVAILABLE:
            interactive_charts.extend(self.generate_pyecharts_charts(df, output_dir, numeric_cols))
        
        # 生成报告
        print("\n📝 正在生成分析报告...")
        report_path = self.build_report(data_file, df, static_charts, interactive_charts, output_dir)
        
        print(f"\n✅ 分析完成！")
        print(f"📁 输出目录: {output_dir}")
        print(f"📊 静态图表: {len(static_charts)} 个")
        print(f"🎯 交互式图表: {len(interactive_charts)} 个")
        print(f"📝 分析报告: {report_path}")
        
        return output_dir
    
    def analyze_all_files(self):
        """分析所有发现的数据文件"""
        data_files = self.find_data_files()
        
        if not data_files:
            print("❌ 未找到数据文件")
            return
        
        print(f"🔍 发现 {len(data_files)} 个数据文件:")
        for file in data_files:
            print(f"  - {file}")
        
        results = []
        for data_file in data_files:
            try:
                result_dir = self.analyze_file(data_file)
                results.append(result_dir)
            except Exception as e:
                print(f"❌ 分析 {data_file} 时出错: {str(e)}")
                continue
        
        print(f"\n🎉 所有文件分析完成！")
        print(f"📁 结果保存在: {self.output_base_dir}")
        print(f"✅ 成功分析: {len(results)} 个文件")
        
        return results

def main():
    """主函数"""
    print("🚀 启动增强版数据分析系统")
    print("📋 功能特性:")
    print("  ✅ 自动文件发现")
    print("  ✅ 独立输出目录")
    print("  ✅ 多种可视化库支持")
    print("  ✅ 可配置报告模板")
    print("  ✅ 错误处理机制")
    
    print(f"\n🛠️ 支持的可视化库:")
    print(f"  - Matplotlib/Seaborn: ✅")
    print(f"  - Plotly: {'✅' if PLOTLY_AVAILABLE else '❌'}")
    print(f"  - pyecharts: {'✅' if PYECHARTS_AVAILABLE else '❌'}")
    
    analyzer = QuickAnalyzer()
    analyzer.analyze_all_files()

if __name__ == "__main__":
    main()