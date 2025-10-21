"""
增强版数据分析系统
支持多种可视化库、统一输出目录、可配置报告模板
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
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
    print("Plotly未安装，跳过交互式图表生成")

try:
    from pyecharts.charts import Bar, Line, Scatter, Pie
    from pyecharts import options as opts
    from pyecharts.globals import ThemeType
    PYECHARTS_AVAILABLE = True
except ImportError:
    PYECHARTS_AVAILABLE = False
    print("pyecharts未安装，跳过ECharts图表生成")

try:
    from bokeh.plotting import figure, save, output_file
    from bokeh.models import HoverTool
    from bokeh.layouts import gridplot
    BOKEH_AVAILABLE = True
except ImportError:
    BOKEH_AVAILABLE = False
    print("Bokeh未安装，跳过Bokeh图表生成")

from report_builder import ReportBuilder

class EnhancedDataAnalyzer:
    """增强版数据分析器"""
    
    def __init__(self, output_base_dir: str = "results"):
        self.output_base_dir = Path(output_base_dir)
        self.current_output_dir = None
        self.analysis_context = {}
        
    def find_data_files(self) -> List[str]:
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
    
    def setup_output_directory(self, data_file: str) -> Path:
        """为每个数据文件创建独立的输出目录"""
        file_stem = Path(data_file).stem
        output_dir = self.output_base_dir / file_stem
        output_dir.mkdir(parents=True, exist_ok=True)
        self.current_output_dir = output_dir
        return output_dir
    
    def load_and_analyze_data(self, data_file: str) -> pd.DataFrame:
        """加载并初步分析数据"""
        print(f"正在分析文件: {data_file}")
        
        # 根据文件类型加载数据
        if data_file.endswith('.csv'):
            df = pd.read_csv(data_file)
        else:
            df = pd.read_excel(data_file)
        
        # 更新分析上下文
        self.analysis_context.update({
            'data_file': data_file,
            'analysis_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'data_shape': f"{df.shape[0]} 行 × {df.shape[1]} 列",
            'file_size': f"{os.path.getsize(data_file) / 1024 / 1024:.2f} MB",
            'memory_usage': f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB"
        })
        
        print(f"数据形状: {df.shape}")
        print(f"列名: {list(df.columns)}")
        
        return df
    
    def generate_basic_info(self, df: pd.DataFrame) -> None:
        """生成基本信息"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        
        # 缺失值分析
        missing_info = df.isnull().sum()
        missing_pct = (missing_info / len(df) * 100).round(2)
        
        basic_info = f"""
### 数据概览
- **总行数**: {df.shape[0]:,}
- **总列数**: {df.shape[1]}
- **数值列**: {len(numeric_cols)} 个
- **分类列**: {len(categorical_cols)} 个  
- **时间列**: {len(datetime_cols)} 个

### 列信息
{df.dtypes.to_string()}
"""
        
        missing_analysis = f"""
### 缺失值统计
| 列名 | 缺失数量 | 缺失比例(%) |
|------|----------|-------------|
"""
        for col in df.columns:
            missing_count = missing_info[col]
            missing_percent = missing_pct[col]
            missing_analysis += f"| {col} | {missing_count} | {missing_percent}% |\n"
        
        self.analysis_context.update({
            'numeric_columns': numeric_cols,
            'categorical_columns': categorical_cols,
            'datetime_columns': datetime_cols,
            'basic_info': basic_info,
            'missing_analysis': missing_analysis,
            'column_info': df.dtypes.to_string()
        })
    
    def generate_static_charts(self, df: pd.DataFrame) -> List[str]:
        """生成静态图表 (matplotlib/seaborn)"""
        static_charts = []
        numeric_cols = self.analysis_context.get('numeric_columns', [])
        
        if len(numeric_cols) == 0:
            return static_charts
        
        # 1. 相关性热图
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 10))
            corr_matrix = df[numeric_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.3f')
            plt.title('数据相关性热图', fontsize=16)
            plt.tight_layout()
            
            chart_path = self.current_output_dir / 'correlation_heatmap.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path))
            print(f"相关性热图已保存: {chart_path}")
        
        # 2. 分布图集合
        n_cols = min(len(numeric_cols), 6)
        if n_cols > 0:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for i, col in enumerate(numeric_cols[:6]):
                if i < len(axes):
                    axes[i].hist(df[col].dropna(), bins=30, alpha=0.7, edgecolor='black')
                    axes[i].set_title(f'{col} 分布')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('频次')
                    axes[i].grid(True, alpha=0.3)
            
            # 隐藏多余的子图
            for i in range(n_cols, len(axes)):
                axes[i].set_visible(False)
                
            plt.tight_layout()
            chart_path = self.current_output_dir / 'distributions.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path))
            print(f"分布图已保存: {chart_path}")
        
        # 3. 箱线图
        if len(numeric_cols) > 0:
            plt.figure(figsize=(12, 8))
            df[numeric_cols].boxplot()
            plt.title('数值变量箱线图')
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            chart_path = self.current_output_dir / 'boxplots.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path))
            print(f"箱线图已保存: {chart_path}")
        
        # 4. 散点图矩阵 (如果变量不太多)
        if 2 <= len(numeric_cols) <= 5:
            plt.figure(figsize=(12, 10))
            pd.plotting.scatter_matrix(df[numeric_cols], alpha=0.6, figsize=(12, 10), diagonal='hist')
            plt.suptitle('散点图矩阵', fontsize=16)
            plt.tight_layout()
            
            chart_path = self.current_output_dir / 'scatter_matrix.png'
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            static_charts.append(str(chart_path))
            print(f"散点图矩阵已保存: {chart_path}")
        
        return static_charts
    
    def generate_plotly_charts(self, df: pd.DataFrame) -> List[str]:
        """生成Plotly交互式图表"""
        if not PLOTLY_AVAILABLE:
            return []
        
        interactive_charts = []
        numeric_cols = self.analysis_context.get('numeric_columns', [])
        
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
            
            fig.update_layout(
                title_text="交互式分布图",
                height=600,
                showlegend=False
            )
            
            chart_path = self.current_output_dir / 'plotly_distributions.html'
            fig.write_html(chart_path)
            interactive_charts.append(str(chart_path))
            print(f"Plotly分布图已保存: {chart_path}")
        
        # 2. 交互式散点图
        if len(numeric_cols) >= 2:
            fig = px.scatter(
                df, 
                x=numeric_cols[0], 
                y=numeric_cols[1],
                title=f'{numeric_cols[0]} vs {numeric_cols[1]}',
                hover_data=numeric_cols[:4]
            )
            
            chart_path = self.current_output_dir / 'plotly_scatter.html'
            fig.write_html(chart_path)
            interactive_charts.append(str(chart_path))
            print(f"Plotly散点图已保存: {chart_path}")
        
        # 3. 交互式相关性热图
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu',
                zmid=0,
                text=corr_matrix.round(3).values,
                texttemplate="%{text}",
                textfont={"size": 10},
                hoverongaps=False
            ))
            
            fig.update_layout(
                title="交互式相关性热图",
                width=600,
                height=600
            )
            
            chart_path = self.current_output_dir / 'plotly_correlation.html'
            fig.write_html(chart_path)
            interactive_charts.append(str(chart_path))
            print(f"Plotly相关性热图已保存: {chart_path}")
        
        return interactive_charts
    
    def generate_pyecharts_charts(self, df: pd.DataFrame) -> List[str]:
        """生成pyecharts图表"""
        if not PYECHARTS_AVAILABLE:
            return []
        
        echarts_charts = []
        numeric_cols = self.analysis_context.get('numeric_columns', [])
        
        # 1. 柱状图
        if len(numeric_cols) > 0:
            col = numeric_cols[0]
            # 创建分箱数据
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
            
            chart_path = self.current_output_dir / 'echarts_bar.html'
            bar.render(str(chart_path))
            echarts_charts.append(str(chart_path))
            print(f"ECharts柱状图已保存: {chart_path}")
        
        return echarts_charts
    
    def generate_statistical_analysis(self, df: pd.DataFrame) -> None:
        """生成统计分析"""
        numeric_cols = self.analysis_context.get('numeric_columns', [])
        
        if len(numeric_cols) > 0:
            # 描述性统计
            desc_stats = df[numeric_cols].describe()
            descriptive_stats = f"""
### 描述性统计表
```
{desc_stats.to_string()}
```
"""
            
            # 相关性分析
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                correlation_analysis = f"""
### 相关性矩阵
```
{corr_matrix.to_string()}
```

### 强相关关系 (|r| > 0.7)
"""
                strong_corrs = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i+1, len(corr_matrix.columns)):
                        corr_val = corr_matrix.iloc[i, j]
                        if abs(corr_val) > 0.7:
                            col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                            strong_corrs.append(f"- **{col1}** 与 **{col2}**: {corr_val:.3f}")
                
                if strong_corrs:
                    correlation_analysis += '\n'.join(strong_corrs)
                else:
                    correlation_analysis += "- 未发现强相关关系 (|r| > 0.7)"
            else:
                correlation_analysis = "需要至少2个数值变量才能进行相关性分析"
            
            self.analysis_context.update({
                'descriptive_stats': descriptive_stats,
                'correlation_analysis': correlation_analysis
            })
    
    def generate_insights(self, df: pd.DataFrame) -> None:
        """生成关键洞察"""
        numeric_cols = self.analysis_context.get('numeric_columns', [])
        
        key_findings = []
        business_recommendations = []
        
        # 数据规模洞察
        key_findings.append(f"- 数据集包含 **{df.shape[0]:,}** 条记录和 **{df.shape[1]}** 个变量")
        
        # 缺失值洞察
        missing_cols = df.columns[df.isnull().any()].tolist()
        if missing_cols:
            key_findings.append(f"- 发现 **{len(missing_cols)}** 个变量存在缺失值: {', '.join(missing_cols[:3])}{'...' if len(missing_cols) > 3 else ''}")
            business_recommendations.append("- 建议制定数据质量改进计划，减少关键字段的缺失值")
        
        # 数值变量洞察
        if len(numeric_cols) > 0:
            key_findings.append(f"- 包含 **{len(numeric_cols)}** 个数值变量，可进行定量分析")
            
            # 相关性洞察
            if len(numeric_cols) > 1:
                corr_matrix = df[numeric_cols].corr()
                max_corr_series = corr_matrix.abs().unstack().sort_values(ascending=False)
                max_corr_series = max_corr_series[max_corr_series < 1.0]  # 排除自相关
                if len(max_corr_series) > 0:
                    max_corr_value = max_corr_series.iloc[0]
                    max_corr_pair = max_corr_series.index[0]
                    
                    key_findings.append(f"- 最强相关关系: **{max_corr_pair[0]}** 与 **{max_corr_pair[1]}** (r={max_corr_value:.3f})")
                    
                    if max_corr_value > 0.8:
                        business_recommendations.append("- 发现高度相关变量，建议检查是否存在多重共线性问题")
                

        
        self.analysis_context.update({
            'key_findings': '\n'.join(key_findings),
            'business_recommendations': '\n'.join(business_recommendations)
        })
    
    def analyze_file(self, data_file: str, report_template: str = "standard") -> None:
        """分析单个数据文件"""
        # 设置输出目录
        output_dir = self.setup_output_directory(data_file)
        print(f"输出目录: {output_dir}")
        
        # 加载数据
        df = self.load_and_analyze_data(data_file)
        
        # 生成基本信息
        self.generate_basic_info(df)
        
        # 生成统计分析
        self.generate_statistical_analysis(df)
        
        # 生成洞察
        self.generate_insights(df)
        
        # 生成图表
        print("正在生成静态图表...")
        static_charts = self.generate_static_charts(df)
        
        print("正在生成交互式图表...")
        interactive_charts = []
        interactive_charts.extend(self.generate_plotly_charts(df))
        interactive_charts.extend(self.generate_pyecharts_charts(df))
        
        # 更新上下文
        self.analysis_context.update({
            'static_charts': static_charts,
            'interactive_charts': interactive_charts,
            'chart_types': ['相关性热图', '分布图', '箱线图', '散点图矩阵', '交互式图表'],
            'additional_libs': ', Plotly, pyecharts' if PLOTLY_AVAILABLE or PYECHARTS_AVAILABLE else ''
        })
        
        # 生成报告
        print("正在生成分析报告...")
        report_builder = ReportBuilder(template_type=report_template)
        report_path = output_dir / f"分析报告_{Path(data_file).stem}.md"
        report_builder.build_report(self.analysis_context, str(report_path))
        
        print(f"\n✅ 分析完成！")
        print(f"📁 输出目录: {output_dir}")
        print(f"📊 静态图表: {len(static_charts)} 个")
        print(f"🎯 交互式图表: {len(interactive_charts)} 个")
        print(f"📝 分析报告: {report_path}")
    
    def analyze_all_files(self, report_template: str = "standard") -> None:
        """分析所有发现的数据文件"""
        data_files = self.find_data_files()
        
        if not data_files:
            print("❌ 未找到数据文件")
            return
        
        print(f"🔍 发现 {len(data_files)} 个数据文件:")
        for file in data_files:
            print(f"  - {file}")
        
        for data_file in data_files:
            print(f"\n{'='*60}")
            print(f"正在分析: {data_file}")
            print(f"{'='*60}")
            
            try:
                self.analyze_file(data_file, report_template)
            except Exception as e:
                print(f"❌ 分析 {data_file} 时出错: {str(e)}")
                continue
        
        print(f"\n🎉 所有文件分析完成！")
        print(f"📁 结果保存在: {self.output_base_dir}")

def main():
    """主函数"""
    print("🚀 启动增强版数据分析系统")
    print("支持的可视化库:")
    print(f"  - Matplotlib/Seaborn: ✅")
    print(f"  - Plotly: {'✅' if PLOTLY_AVAILABLE else '❌'}")
    print(f"  - pyecharts: {'✅' if PYECHARTS_AVAILABLE else '❌'}")
    print(f"  - Bokeh: {'✅' if BOKEH_AVAILABLE else '❌'}")
    
    analyzer = EnhancedDataAnalyzer()
    
    # 可以选择不同的报告模板: "standard", "detailed", "executive"
    analyzer.analyze_all_files(report_template="detailed")

if __name__ == "__main__":
    main()