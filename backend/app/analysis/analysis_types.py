"""
分析类型配置和框架定义
支持可扩展的分析类型架构
"""

from enum import Enum
from typing import Dict, List, Callable
from dataclasses import dataclass

class AnalysisType(Enum):
    """分析类型枚举"""
    DEFAULT = "default"
    DISTRIBUTION = "distribution"
    TREND = "trend"
    CORRELATION = "correlation"
    COMPARISON = "comparison"
    # 未来可以添加更多类型
    # CLUSTERING = "clustering"

@dataclass
class AnalysisConfig:
    """分析配置类"""
    name: str
    display_name: str
    description: str
    data_requirements: List[str]
    preprocessing_steps: List[str]
    chart_types: List[str]
    libraries: List[str]

# 分析类型配置
ANALYSIS_CONFIGS: Dict[AnalysisType, AnalysisConfig] = {
    AnalysisType.DEFAULT: AnalysisConfig(
        name="default",
        display_name="默认流程",
        description="综合数据分析，包含多种图表类型的全面分析",
        data_requirements=["数值型数据", "分类型数据"],
        preprocessing_steps=["数据清洗", "类型识别", "缺失值处理"],
        chart_types=["散点图", "直方图", "箱线图", "相关性热图", "分布图"],
        libraries=["matplotlib", "seaborn", "plotly", "pyecharts", "bokeh"]
    ),
    
    AnalysisType.DISTRIBUTION: AnalysisConfig(
        name="distribution",
        display_name="分布分析",
        description="专注于数据的统计特性、集中趋势和形状分析",
        data_requirements=["数值型数据（连续或离散）", "缺失值<10%"],
        preprocessing_steps=["缺失值处理", "异常值检测", "数据标准化"],
        chart_types=[
            "直方图", "核密度估计图", "箱线图", "小提琴图", 
            "累积分布函数图", "Q-Q图", "经验累积分布图", 
            "茎叶图", "频率多边形图", "Ogive图"
        ],
        libraries=["matplotlib", "seaborn", "plotly", "pyecharts", "bokeh"]
    ),
    
    AnalysisType.TREND: AnalysisConfig(
        name="trend",
        display_name="趋势分析",
        description="考察随时间或有序变量的变化模式，适用于时间序列预测和模式识别",
        data_requirements=[
            "时间序列数据（数值+时间戳）或有序数值",
            "时间戳需连续或均匀间隔",
            "多序列需对齐时间"
        ],
        preprocessing_steps=[
            "时间格式化", "缺失值填充", "去噪处理", 
            "季节分解", "平稳性检验", "差分处理"
        ],
        chart_types=[
            "折线图", "面积图", "步阶图", "季节性分解图",
            "移动平均图", "指数平滑图", "自相关图", "部分自相关图",
            "趋势线图", "烛台图"
        ],
        libraries=["matplotlib", "seaborn", "plotly", "statsmodels", "mplfinance"]
    ),
    
    AnalysisType.CORRELATION: AnalysisConfig(
        name="correlation",
        display_name="相关性分析",
        description="探讨变量间关系强度和方向，适用于因果假设生成和多变量关系分析",
        data_requirements=[
            "多列数值型数据（连续或离散）",
            "至少两列数值，缺失值需处理（<5%）",
            "避免多重共线性（检查df.corr()>0.8）",
            "网络图需节点-边权重（如edge_list = [(A, B, corr)]）"
        ],
        preprocessing_steps=[
            "标准化：Z-score或归一化", 
            "缺失值：插值或删除", 
            "非线性相关：Spearman/Kendall系数"
        ],
        chart_types=[
            "散点图", "热力图", "气泡图", "相关矩阵图", "联合图",
            "对角图", "回归线图", "相关网络图", "平行坐标图", "径向相关图"
        ],
        libraries=["matplotlib", "seaborn", "plotly", "pyecharts", "bokeh"]
    ),
    
    AnalysisType.COMPARISON: AnalysisConfig(
        name="comparison",
        display_name="比较分析",
        description="比较组间差异，适用于A/B测试和分组评估",
        data_requirements=[
            "数值+类别型（分组变量，如地区）",
            "长格式（category | value）或宽格式（每列一组）",
            "类别数有限（<20，饼图<5），数值可连续或离散",
            "分组需明确（无重叠类别）",
            "误差棒需统计数据（如均值、标准差）"
        ],
        preprocessing_steps=[
            "聚合：分组均值（df.groupby('region')['sales'].mean()）",
            "缺失值：填充分组均值",
            "标准化：百分比（df / df.sum() * 100）"
        ],
        chart_types=[
            "柱状图", "分组柱状图", "堆叠柱状图", "误差棒图", "点图",
            "雷达图", "瀑布图", "热图树状图", "子弹图", "四象限图"
        ],
        libraries=["matplotlib", "seaborn", "plotly", "pyecharts", "bokeh"]
    )
}

def get_analysis_config(analysis_type: AnalysisType) -> AnalysisConfig:
    """获取分析配置"""
    return ANALYSIS_CONFIGS.get(analysis_type)

def get_available_analysis_types() -> List[Dict[str, str]]:
    """获取所有可用的分析类型"""
    return [
        {
            "type": analysis_type.value,
            "display_name": config.display_name,
            "description": config.description
        }
        for analysis_type, config in ANALYSIS_CONFIGS.items()
    ]