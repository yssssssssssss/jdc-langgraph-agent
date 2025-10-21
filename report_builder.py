"""
报告构建器 - 控制Markdown报告的内容架构
"""
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

class ReportBuilder:
    """统一的报告生成器，控制MD文件的内容架构"""
    
    def __init__(self, template_type="standard"):
        self.template_type = template_type
        
    def build_report(self, context: Dict[str, Any], output_path: str) -> None:
        """
        根据上下文生成报告
        
        Args:
            context: 包含分析结果的字典
            output_path: 输出文件路径
        """
        if self.template_type == "standard":
            content = self._build_standard_template(context)
        elif self.template_type == "detailed":
            content = self._build_detailed_template(context)
        elif self.template_type == "executive":
            content = self._build_executive_template(context)
        else:
            content = self._build_standard_template(context)
            
        # 写入文件
        Path(output_path).write_text(content, encoding='utf-8')
        print(f"报告已生成: {output_path}")
    
    def _build_standard_template(self, ctx: Dict[str, Any]) -> str:
        """标准报告模板"""
        return f"""# 数据分析报告

## 📊 项目概览
- **数据文件**: {ctx.get('data_file', 'N/A')}
- **分析时间**: {ctx.get('analysis_time', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}
- **数据规模**: {ctx.get('data_shape', 'N/A')}
- **分析维度**: {len(ctx.get('numeric_columns', []))} 个数值维度

## 🔍 数据概览
### 基本信息
{ctx.get('basic_info', '暂无基本信息')}

### 数据质量
{ctx.get('data_quality', '暂无数据质量信息')}

## 📈 统计分析
### 描述性统计
{ctx.get('descriptive_stats', '暂无描述性统计')}

### 相关性分析
{ctx.get('correlation_analysis', '暂无相关性分析')}

## 🎨 可视化结果
### 静态图表
{self._format_static_charts(ctx.get('static_charts', []))}

### 交互式图表
{self._format_interactive_charts(ctx.get('interactive_charts', []))}

## 💡 关键发现
{ctx.get('key_findings', '暂无关键发现')}

## 🎯 业务建议
{ctx.get('business_recommendations', '暂无业务建议')}

## 📋 技术说明
- **分析工具**: Python, Pandas, Matplotlib, Seaborn{ctx.get('additional_libs', '')}
- **图表类型**: {', '.join(ctx.get('chart_types', []))}
- **输出格式**: PNG (静态), HTML (交互式)

---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    def _build_detailed_template(self, ctx: Dict[str, Any]) -> str:
        """详细报告模板 - 包含更多技术细节"""
        return f"""# 详细数据分析报告

## 🎯 执行摘要
{ctx.get('executive_summary', '暂无执行摘要')}

## 📊 数据源信息
- **文件路径**: {ctx.get('data_file', 'N/A')}
- **文件大小**: {ctx.get('file_size', 'N/A')}
- **数据形状**: {ctx.get('data_shape', 'N/A')}
- **内存使用**: {ctx.get('memory_usage', 'N/A')}

## 🔬 数据探索
### 列信息
{ctx.get('column_info', '暂无列信息')}

### 缺失值分析
{ctx.get('missing_analysis', '暂无缺失值分析')}

### 数据类型分布
{ctx.get('dtype_distribution', '暂无数据类型信息')}

## 📊 统计分析
### 单变量分析
{ctx.get('univariate_analysis', '暂无单变量分析')}

### 双变量分析
{ctx.get('bivariate_analysis', '暂无双变量分析')}

### 多变量分析
{ctx.get('multivariate_analysis', '暂无多变量分析')}

## 🎨 可视化分析
### 分布分析图表
{self._format_static_charts(ctx.get('distribution_charts', []))}

### 关系分析图表
{self._format_static_charts(ctx.get('relationship_charts', []))}

### 交互式仪表板
{self._format_interactive_charts(ctx.get('interactive_charts', []))}

## 🔍 深度洞察
### 异常值检测
{ctx.get('outlier_analysis', '暂无异常值分析')}

### 模式识别
{ctx.get('pattern_recognition', '暂无模式识别')}

### 趋势分析
{ctx.get('trend_analysis', '暂无趋势分析')}

## 💼 业务价值
### 关键指标
{ctx.get('key_metrics', '暂无关键指标')}

### 业务影响
{ctx.get('business_impact', '暂无业务影响分析')}

### 行动建议
{ctx.get('action_items', '暂无行动建议')}

## 🛠️ 技术附录
### 分析方法
{ctx.get('methodology', '暂无方法说明')}

### 工具链
{ctx.get('tech_stack', '暂无工具链信息')}

### 代码仓库
{ctx.get('code_repository', '暂无代码仓库信息')}

---
*详细报告生成于: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    def _build_executive_template(self, ctx: Dict[str, Any]) -> str:
        """高管报告模板 - 简洁的业务导向"""
        return f"""# 执行摘要报告

## 🎯 核心发现
{ctx.get('executive_summary', '暂无核心发现')}

## 📊 关键指标
{ctx.get('key_metrics_summary', '暂无关键指标')}

## 💡 业务建议
{ctx.get('business_recommendations', '暂无业务建议')}

## 📈 影响评估
{ctx.get('impact_assessment', '暂无影响评估')}

## 🚀 下一步行动
{ctx.get('next_steps', '暂无下一步行动')}

---
*基于 {ctx.get('data_file', 'N/A')} 的分析结果*
*报告时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    def _format_static_charts(self, charts: List[str]) -> str:
        """格式化静态图表列表"""
        if not charts:
            return "暂无静态图表"
        
        formatted = []
        for chart in charts:
            chart_name = Path(chart).stem.replace('_', ' ').title()
            formatted.append(f"- **{chart_name}**: ![{chart_name}]({chart})")
        
        return '\n'.join(formatted)
    
    def _format_interactive_charts(self, charts: List[str]) -> str:
        """格式化交互式图表列表"""
        if not charts:
            return "暂无交互式图表"
        
        formatted = []
        for chart in charts:
            chart_name = Path(chart).stem.replace('_', ' ').title()
            formatted.append(f"- **{chart_name}**: [查看交互式图表]({chart})")
        
        return '\n'.join(formatted)

# 预定义模板配置
TEMPLATE_CONFIGS = {
    "standard": {
        "name": "标准分析报告",
        "description": "包含完整分析流程的标准报告"
    },
    "detailed": {
        "name": "详细技术报告", 
        "description": "包含技术细节和深度分析的详细报告"
    },
    "executive": {
        "name": "高管摘要报告",
        "description": "面向决策层的简洁业务报告"
    }
}

def get_available_templates():
    """获取可用的报告模板"""
    return TEMPLATE_CONFIGS