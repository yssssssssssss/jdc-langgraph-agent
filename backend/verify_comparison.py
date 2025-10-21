#!/usr/bin/env python3
"""
比较分析功能验证脚本
验证ComparisonAnalyzer是否能正常工作
"""

import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from app.analysis.comparison_analysis import ComparisonAnalyzer

def create_test_data():
    """创建测试数据"""
    np.random.seed(42)
    
    # 创建模拟的销售数据
    regions = ['北京', '上海', '广州', '深圳', '杭州']
    products = ['产品A', '产品B', '产品C']
    
    data = []
    for _ in range(200):
        region = np.random.choice(regions)
        product = np.random.choice(products)
        
        # 根据地区和产品设置不同的基础值
        base_sales = {'北京': 1000, '上海': 1200, '广州': 800, '深圳': 1100, '杭州': 900}[region]
        product_factor = {'产品A': 1.0, '产品B': 1.2, '产品C': 0.8}[product]
        
        sales = base_sales * product_factor + np.random.normal(0, 100)
        profit = sales * 0.2 + np.random.normal(0, 20)
        customer_count = int(sales / 50 + np.random.normal(0, 5))
        satisfaction = np.random.uniform(3.0, 5.0)
        
        data.append({
            'region': region,
            'product_category': product,
            'sales': max(0, sales),
            'profit': profit,
            'customer_count': max(1, customer_count),
            'satisfaction_score': satisfaction
        })
    
    return pd.DataFrame(data)

def test_comparison_analyzer():
    """测试比较分析器"""
    print("=== 比较分析功能验证 ===\n")
    
    # 1. 创建测试数据
    print("1. 创建测试数据...")
    test_data = create_test_data()
    print(f"   - 数据行数: {len(test_data)}")
    print(f"   - 数据列数: {len(test_data.columns)}")
    print(f"   - 列名: {list(test_data.columns)}")
    print()
    
    # 2. 创建输出目录
    output_dir = Path(__file__).parent / "verification_output"
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    output_dir.mkdir(exist_ok=True)
    print(f"2. 创建输出目录: {output_dir}")
    print()
    
    # 3. 初始化分析器
    print("3. 初始化比较分析器...")
    try:
        analyzer = ComparisonAnalyzer(test_data, str(output_dir))
        print("   ✓ 分析器初始化成功")
    except Exception as e:
        print(f"   ✗ 分析器初始化失败: {e}")
        return False
    print()
    
    # 4. 执行数据预处理
    print("4. 执行数据预处理...")
    try:
        analyzer.preprocess_data()
        print(f"   ✓ 数据预处理成功")
        print(f"   - 数值列: {analyzer.numeric_columns}")
        print(f"   - 分类列: {analyzer.categorical_columns}")
    except Exception as e:
        print(f"   ✗ 数据预处理失败: {e}")
        return False
    print()
    
    # 5. 测试单个图表生成方法
    print("5. 测试单个图表生成方法...")
    test_methods = [
        ('柱状图-matplotlib', analyzer.create_bar_chart_matplotlib),
        ('柱状图-seaborn', analyzer.create_bar_chart_seaborn),
        ('分组柱状图-plotly', analyzer.create_grouped_bar_chart_plotly),
        ('雷达图-pyecharts', analyzer.create_radar_chart_pyecharts),
        ('四象限图-bokeh', analyzer.create_quadrant_chart_bokeh)
    ]
    
    success_count = 0
    for name, method in test_methods:
        try:
            result = method()
            if result:
                print(f"   ✓ {name}: {result}")
                success_count += 1
            else:
                print(f"   ⚠ {name}: 返回None")
        except Exception as e:
            print(f"   ✗ {name}: {e}")
    
    print(f"   单个方法测试成功率: {success_count}/{len(test_methods)}")
    print()
    
    # 6. 执行完整分析
    print("6. 执行完整分析...")
    try:
        charts = analyzer.analyze()
        print("   ✓ 完整分析执行成功")
        
        # 统计生成的图表
        total_charts = 0
        for library, chart_list in charts.items():
            count = len(chart_list)
            total_charts += count
            if count > 0:
                print(f"   - {library}: {count} 个图表")
        
        print(f"   - 总计: {total_charts} 个图表")
        
    except Exception as e:
        print(f"   ✗ 完整分析执行失败: {e}")
        return False
    print()
    
    # 7. 生成分析报告
    print("7. 生成分析报告...")
    try:
        report = analyzer.generate_analysis_report()
        report_file = output_dir / "analysis_report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"   ✓ 分析报告生成成功: {report_file}")
    except Exception as e:
        print(f"   ✗ 分析报告生成失败: {e}")
        return False
    print()
    
    # 8. 检查输出文件
    print("8. 检查输出文件...")
    output_files = list(output_dir.glob("*"))
    print(f"   - 输出文件总数: {len(output_files)}")
    
    file_types = {}
    for file in output_files:
        ext = file.suffix.lower()
        file_types[ext] = file_types.get(ext, 0) + 1
    
    for ext, count in file_types.items():
        print(f"   - {ext} 文件: {count} 个")
    print()
    
    print("=== 验证完成 ===")
    return True

if __name__ == "__main__":
    success = test_comparison_analyzer()
    if success:
        print("✓ 比较分析功能验证通过")
    else:
        print("✗ 比较分析功能验证失败")
        sys.exit(1)