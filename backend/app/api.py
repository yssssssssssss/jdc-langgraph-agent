from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uuid
import os
import shutil
from pathlib import Path
from .models import Task
from .analysis.runner import run_analysis
from .analysis.analysis_types import AnalysisType, ANALYSIS_CONFIGS

app = FastAPI()

# 允许所有来源的跨域请求，方便前后端联调
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import the centralized task database
from .tasks_db import tasks

@app.get("/api/analysis-types")
async def get_analysis_types():
    """
    获取所有可用的分析类型
    """
    analysis_types = []
    for analysis_type, config in ANALYSIS_CONFIGS.items():
        analysis_types.append({
            "type": analysis_type.value,
            "name": config.display_name,
            "description": config.description,
            "data_requirements": config.data_requirements,
            "preprocessing_steps": config.preprocessing_steps,
            "chart_types": config.chart_types,
            "required_libraries": config.libraries
        })
    
    return {"analysis_types": analysis_types}

@app.post("/api/upload")
async def upload_file(
    background_tasks: BackgroundTasks, 
    file: UploadFile = File(...),
    analysis_type: str = Form("DEFAULT")
):
    """
    接收文件上传，创建分析任务，并立即返回任务ID。
    
    Args:
        file: 上传的数据文件
        analysis_type: 分析类型 (DEFAULT, DISTRIBUTION, 等)
    """
    task_id = str(uuid.uuid4())
    
    # 调试日志
    print(f"[DEBUG] 接收到的分析类型: '{analysis_type}' (类型: {type(analysis_type)})")
    
    # 验证分析类型
    try:
        analysis_enum = AnalysisType(analysis_type)
        config = ANALYSIS_CONFIGS[analysis_enum]
        print(f"[DEBUG] 分析类型验证成功: {analysis_enum}")
    except ValueError as e:
        print(f"[DEBUG] 分析类型验证失败: {e}")
        return JSONResponse(
            status_code=400,
            content={"error": f"Invalid analysis type: {analysis_type}"}
        )
    
    # 创建任务专属目录
    upload_dir = f"uploads/{task_id}"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)

    # 保存上传的文件
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # 初始化任务状态
    tasks[task_id] = Task(
        id=task_id, 
        status="pending", 
        log=[f"任务创建成功，文件 '{file.filename}' 已上传。开始 {config.name} 分析..."]
    )
    
    # 将耗时的分析任务添加到后台执行
    background_tasks.add_task(run_analysis, file_path, task_id, analysis_type)
    
    tasks[task_id].status = "processing"

    return {"task_id": task_id, "analysis_type": analysis_type, "analysis_name": config.name}

@app.get("/api/status/{task_id}")
async def get_task_status(task_id: str):
    """
    根据任务ID查询任务的当前状态和日志。
    """
    task = tasks.get(task_id)
    if not task:
        # Fallback: if results exist on disk, consider task complete
        results_dir = Path("full_results") / task_id
        zip_path = Path("full_results") / f"analysis_results_{task_id}.zip"
        if results_dir.exists() and any(results_dir.iterdir()) or zip_path.exists():
            return {
                "id": task_id,
                "status": "complete",
                "log": [
                    "Recovered status: results detected on disk.",
                    f"Results directory: {results_dir}",
                    f"Zip exists: {zip_path.exists()}"
                ]
            }
        return JSONResponse(status_code=404, content={"message": "任务未找到"})
    return task

@app.get("/api/results/{task_id}")
async def get_results(task_id: str):
    """
    获取分析结果的预览信息（图片和HTML文件列表）。
    """
    task = tasks.get(task_id)
    results_dir = Path("full_results") / task_id
    if not task:
        # 允许回退：如果任务不在内存但磁盘上有结果，则继续提供结果
        if not results_dir.exists():
            return JSONResponse(status_code=404, content={"message": "任务未找到"})
    else:
        if task.status != "complete":
            return JSONResponse(status_code=400, content={"message": "任务尚未完成"})
        if not results_dir.exists():
            return JSONResponse(status_code=404, content={"message": "结果目录未找到"})

    # 查找所有图片和HTML文件
    files = [f.name for f in results_dir.iterdir() if f.suffix.lower() in ['.png', '.html', '.md']]

    # 为该任务的结果创建一个静态文件服务路由，以便前端可以访问
    # 使用 try-except 避免重复挂载
    try:
        app.mount(f"/results/{task_id}", StaticFiles(directory=results_dir), name=f"results-{task_id}")
    except RuntimeError:
        print(f"Static route for task {task_id} already exists.")

    file_urls = [f"http://localhost:7000/results/{task_id}/{file}" for file in files]

    return {"files": file_urls}

@app.get("/api/download/{task_id}")
async def download_results(task_id: str):
    """
    下载打包后的分析结果ZIP文件。
    """
    task = tasks.get(task_id)
    zip_path = Path("full_results") / f"analysis_results_{task_id}.zip"
    # 允许回退：如果任务不在内存但磁盘上存在ZIP，则允许下载
    if not task:
        if not zip_path.exists():
            return JSONResponse(status_code=404, content={"message": "任务未找到"})
    else:
        if task.status != "complete":
            return JSONResponse(status_code=400, content={"message": "任务尚未完成"})
        if not zip_path.exists():
            return JSONResponse(status_code=404, content={"message": "结果压缩文件未找到"})

    return FileResponse(path=str(zip_path), media_type='application/zip', filename=zip_path.name)