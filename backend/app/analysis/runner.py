import time
import shutil
from pathlib import Path
from typing import Callable
import traceback

# Import the shared task database
from app.tasks_db import tasks as tasks_db

# Import modularized functions
from .data_loader import load_and_prepare_data
from .report_generator import generate_comprehensive_report
from .chart_generators import matplotlib_charts, seaborn_charts, plotly_charts, pyecharts_charts, bokeh_charts

# Import analysis types and analyzers
from .analysis_types import AnalysisType, ANALYSIS_CONFIGS
from .distribution_analysis import DistributionAnalyzer
from .trend_analysis import TrendAnalyzer
from .correlation_analysis import CorrelationAnalyzer
from .comparison_analysis import ComparisonAnalyzer

def update_status(task_id: str, message: str, status: str = "processing"):
    """Updates the status and log of a task in the shared database."""
    if task_id in tasks_db:
        task = tasks_db[task_id]
        # Append log first
        task.log.append(message)
        # Avoid downgrading terminal states (complete/failed) back to processing
        if not (status == "processing" and task.status in ("complete", "failed")):
            task.status = status
        # Safe console output without emojis
        print(f"[Task {task_id}] {message}")
    else:
        print(f"[ERROR] Task ID {task_id} not found in tasks_db for message: {message}")


def run_analysis(file_path: str, task_id: str, analysis_type: str = "DEFAULT"):
    """
    The main analysis function to be run in the background.
    
    Args:
        file_path: Path to the data file
        task_id: Unique task identifier
        analysis_type: Type of analysis to perform (DEFAULT, DISTRIBUTION, etc.)
    """
    base_dir = Path(__file__).resolve().parent.parent.parent
    results_dir = base_dir / "full_results"
    data_dir = base_dir / "data"
    task_results_dir = results_dir / task_id
    
    try:
        task_results_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取分析配置
        try:
            analysis_enum = AnalysisType(analysis_type)
            config = ANALYSIS_CONFIGS[analysis_enum]
            update_status(task_id, f"Starting {config.name} analysis...")
        except ValueError:
            update_status(task_id, f"Unknown analysis type: {analysis_type}. Using DEFAULT.", "failed")
            return
        except Exception as e:
            update_status(task_id, f"Error loading analysis configuration: {e}", "failed")
            return

        update_status(task_id, "Loading and preparing data...")
        df, numeric_columns, categorical_columns = load_and_prepare_data(file_path)
        if df is None:
            update_status(task_id, "Failed to load data.", "failed")
            return
        update_status(task_id, f"Data loaded successfully. Found {len(numeric_columns)} numeric and {len(categorical_columns)} categorical columns.")

        # 根据分析类型执行不同的处理流程
        if analysis_enum == AnalysisType.DISTRIBUTION:
            # 分布分析流程
            update_status(task_id, "Running distribution analysis...")
            analyzer = DistributionAnalyzer(task_results_dir)
            all_charts = analyzer.run_analysis(df)
            
        elif analysis_enum == AnalysisType.TREND:
            # 趋势分析流程
            update_status(task_id, "Running trend analysis...")
            analyzer = TrendAnalyzer(task_results_dir)
            all_charts = analyzer.run_analysis(df)
            
        elif analysis_enum == AnalysisType.CORRELATION:
            # 相关性分析流程
            update_status(task_id, "Running correlation analysis...")
            analyzer = CorrelationAnalyzer(df, task_results_dir)
            all_charts = analyzer.run_analysis(df)
            
        elif analysis_enum == AnalysisType.COMPARISON:
            # 比较分析流程
            update_status(task_id, "Running comparison analysis...")
            analyzer = ComparisonAnalyzer(df, task_results_dir)
            all_charts = analyzer.analyze()
            
        else:
            # 默认分析流程
            update_status(task_id, "Running default analysis...")
            
            # Collect all generated charts
            all_charts = {
                'matplotlib': [],
                'seaborn': [],
                'plotly': [],
                'pyecharts': [],
                'bokeh': []
            }

            chart_generators = {
                "Matplotlib": (matplotlib_charts.generate_matplotlib_charts, 'matplotlib'),
                "Seaborn": (seaborn_charts.generate_seaborn_charts, 'seaborn'),
                "Plotly": (plotly_charts.generate_plotly_charts, 'plotly'),
                "Pyecharts": (pyecharts_charts.generate_pyecharts_charts, 'pyecharts'),
                "Bokeh": (bokeh_charts.generate_bokeh_charts, 'bokeh'),
            }

            for name, (generator_func, key) in chart_generators.items():
                update_status(task_id, f"Generating {name} charts...")
                try:
                    chart_files = generator_func(df, numeric_columns, categorical_columns, task_results_dir)
                    if chart_files:
                        all_charts[key] = chart_files
                    update_status(task_id, f"{name} charts generated successfully.")
                except Exception as e:
                    error_msg = f"Failed to generate {name} charts: {e}"
                    update_status(task_id, error_msg)
                    traceback.print_exc()

        update_status(task_id, "Generating final report...")
        try:
            generate_comprehensive_report(df, numeric_columns, all_charts, task_results_dir, Path(file_path).name)
            update_status(task_id, "Report generated.")
        except Exception as e:
            update_status(task_id, f"Report generation failed: {e}")
            traceback.print_exc()

        update_status(task_id, "Compressing results...")
        # Create zip with a stable name expected by download endpoint
        shutil.make_archive(str(results_dir / f"analysis_results_{task_id}"), 'zip', task_results_dir)
        update_status(task_id, "Results compressed.")

        update_status(task_id, "Analysis complete.", "complete")

    except Exception as e:
        error_full_traceback = traceback.format_exc()
        error_message = f"An unexpected error occurred during analysis: {e}"
        print(f"[ERROR] {error_message}\n{error_full_traceback}")
        update_status(task_id, error_message, "failed")
    
    finally:
        try:
            source_file = Path(file_path)
            
            # 检查源文件是否存在
            if not source_file.exists():
                # 只记录日志，避免覆盖任务状态
                if task_id in tasks_db:
                    tasks_db[task_id].log.append(f"Source file {source_file.name} no longer exists, skipping move operation.")
                print(f"[Task {task_id}] Source file {source_file.name} no longer exists, skipping move operation.")
                return
            
            # 确保data目录存在
            data_dir.mkdir(exist_ok=True)
            
            # 生成目标文件路径，如果文件已存在则生成唯一名称
            target_file = data_dir / source_file.name
            counter = 1
            original_stem = source_file.stem
            original_suffix = source_file.suffix
            
            while target_file.exists():
                new_name = f"{original_stem}_{counter}{original_suffix}"
                target_file = data_dir / new_name
                counter += 1
            
            # 使用copy而不是move，保留原始文件
            shutil.copy2(str(source_file), str(target_file))
            # 只记录日志，避免覆盖任务状态
            if task_id in tasks_db:
                tasks_db[task_id].log.append(f"Copied original file to '{data_dir.name}' directory as '{target_file.name}'.")
            print(f"[Task {task_id}] Copied original file to '{data_dir.name}' directory as '{target_file.name}'.")
            
            # 可选：删除原始文件（如果需要move行为）
            # source_file.unlink()
            
        except Exception as e:
            move_error = f"Could not copy original file to data directory: {e}"
            print(f"[WARNING] {move_error}")
            # 不要在finally块中更新任务状态，避免覆盖已完成的状态
            # 只记录警告日志，不影响任务的完成状态
            if task_id in tasks_db:
                tasks_db[task_id].log.append(f"WARNING: {move_error}")