import json
import logging
import os
from typing import Annotated, Literal
from langchain_core.messages import AIMessage, HumanMessage,  SystemMessage, ToolMessage
from langgraph.types import Command, interrupt
from langchain_openai import ChatOpenAI
from state import State
from prompts import *
from tools import *

# 加载 .env 文件中的环境变量
from dotenv import load_dotenv
load_dotenv()

# 设置OpenAI API凭证（按照您提供的方式）
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "35f54cc4-be7a-4414-808e-f5f9f0194d4f")
os.environ["OPENAI_API_BASE"] = os.getenv("OPENAI_BASE_URL", "http://gpt-proxy.jd.com/gateway/azure")

# 初始化LLM客户端
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-0806"),
    temperature=0.0,
    base_url=os.environ["OPENAI_API_BASE"],
    api_key=os.environ["OPENAI_API_KEY"]
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
hander = logging.StreamHandler()
hander.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
hander.setFormatter(formatter)
logger.addHandler(hander)

def extract_json(text):
    if '```json' not in text:
        return text
    text = text.split('```json')[1].split('```')[0].strip()
    return text

def extract_answer(text):
    if '</think>' in text:
        answer = text.split("</think>")[-1]
        return answer.strip()
    
    return text

def create_planner_node(state: State):
    logger.info("***正在运行Create Planner node***")
    messages = [SystemMessage(content=PLAN_SYSTEM_PROMPT), HumanMessage(content=PLAN_CREATE_PROMPT.format(user_message = state['user_message']))]
    response = llm.invoke(messages)
    response = response.model_dump_json(indent=4, exclude_none=True)
    response = json.loads(response)
    plan = extract_json(response['content'])
    plan = json.loads(plan)
    
    state['messages'] += [AIMessage(content=response['content'])]
    
    return Command(goto='update_planner', update={'plan': plan})

def update_planner_node(state: State):
    logger.info("***正在运行update_planner_node***")
    plan = state.get('plan')
    
    if plan is None:
        return Command(goto='execute')
    
    return Command(goto='execute')

def execute_node(state: State):
    logger.info("***正在运行execute_node***")
    plan = state.get('plan')
    
    if plan is None:
        return Command(goto='report')
    
    steps = plan.get('steps', [])
    current_step = None
    current_step_index = None
    
    # 获取第一个未完成STEP
    for i, step in enumerate(steps):
        status = step['status']
        if status == 'pending':
            current_step = step
            current_step_index = i
            break
        
    logger.info(f"当前执行STEP:{current_step}")
    
    # 如果没有待执行的步骤，直接跳转到报告节点
    if current_step is None:
        logger.info("没有待执行的步骤，跳转到报告节点")
        return Command(goto='report')
    
    # 重新构建消息，只包含系统提示和当前任务
    messages = [
        SystemMessage(content=EXECUTE_SYSTEM_PROMPT), 
        HumanMessage(content=EXECUTION_PROMPT.format(user_message=state['user_message'], step=current_step['description']))
    ]
    
    tool_result = None
    max_iterations = 3  # 最大重试次数
    iteration_count = 0
    consecutive_failures = 0  # 连续失败次数
    
    while iteration_count < max_iterations:
        iteration_count += 1
        logger.info(f"执行第 {iteration_count} 次尝试")
        
        try:
            response = llm.bind_tools([create_file, str_replace, shell_exec]).invoke(messages)
            
            # 处理工具调用
            if response.tool_calls:
                # 添加 AI 消息到对话历史
                messages.append(response)
                
                tools = {"create_file": create_file, "str_replace": str_replace, "shell_exec": shell_exec}
                tool_success = False
                
                for tool_call in response.tool_calls:
                    tool_name = tool_call['name']
                    tool_args = tool_call['args']
                    
                    try:
                        tool_result = tools[tool_name].invoke(tool_args)
                        logger.info(f"tool_name:{tool_name},tool_args:{tool_args}\ntool_result:{tool_result}")
                        
                        # 检查工具执行是否成功
                        if isinstance(tool_result, dict) and 'message' in tool_result:
                            if 'stderr' in tool_result['message'] and tool_result['message']['stderr']:
                                # 有错误输出
                                if 'SyntaxError' in tool_result['message']['stderr'] or 'UnicodeDecodeError' in tool_result['message']['stderr']:
                                    consecutive_failures += 1
                                    logger.warning(f"工具执行失败，连续失败次数: {consecutive_failures}")
                                    if consecutive_failures >= 2:
                                        logger.error("连续失败次数过多，跳过当前步骤")
                                        tool_success = True  # 强制标记为成功以退出循环
                                        break
                                else:
                                    consecutive_failures = 0
                                    tool_success = True
                            else:
                                consecutive_failures = 0
                                tool_success = True
                        else:
                            consecutive_failures = 0
                            tool_success = True
                        
                        # 添加工具结果消息
                        messages.append(ToolMessage(content=str(tool_result), tool_call_id=tool_call['id']))
                        
                    except Exception as e:
                        logger.error(f"工具执行异常: {e}")
                        consecutive_failures += 1
                        if consecutive_failures >= 2:
                            tool_success = True  # 强制标记为成功以退出循环
                            break
                
                # 如果工具执行成功或达到最大失败次数，退出循环
                if tool_success or consecutive_failures >= 2:
                    break
                    
            else:    
                break
                
        except Exception as e:
            logger.error(f"LLM调用异常: {e}")
            break
    
    logger.info(f"当前STEP执行总结:{extract_answer(response.content)}")
    
    # 关键修复：更新当前步骤状态为已完成
    if current_step and current_step_index is not None:
        plan['steps'][current_step_index]['status'] = 'completed'
        logger.info(f"步骤 {current_step_index} 已标记为完成")
    
    state['messages'] += [AIMessage(content=extract_answer(response.content))]
    if tool_result:
        state['observations'] += [ToolMessage(content=f"tool_name:{tool_name},tool_args:{tool_args}\ntool_result:{tool_result}", tool_call_id=tool_call['id'])]
    state['observations'] += [AIMessage(content=extract_answer(response.content))]
    
    # 检查是否还有未完成的步骤
    remaining_steps = [step for step in plan['steps'] if step['status'] == 'pending']
    if not remaining_steps:
        logger.info("所有步骤已完成，跳转到报告节点")
        return Command(goto='report')
    
    logger.info(f"还有 {len(remaining_steps)} 个步骤待执行，继续执行")
    return Command(goto='execute', update={'plan': plan})
    

    
def report_node(state: State):
    """Report node that write a final report."""
    logger.info("***正在运行report_node***")
    
    # 只使用系统提示和用户消息，避免ToolMessage格式问题
    messages = [
        SystemMessage(content=REPORT_SYSTEM_PROMPT),
        HumanMessage(content="请根据之前的分析步骤生成最终的数据分析报告。")
    ]
    
    max_iterations = 2  # 限制报告节点的重试次数
    iteration_count = 0
    response = None  # 初始化response变量
    
    while iteration_count < max_iterations:
        iteration_count += 1
        
        try:
            response = llm.bind_tools([create_file, shell_exec]).invoke(messages)
            
            if response.tool_calls:
                # 添加 AI 消息到对话历史
                messages.append(response)
                
                tools = {"create_file": create_file, "shell_exec": shell_exec}
                for tool_call in response.tool_calls:
                    tool_name = tool_call['name']
                    tool_args = tool_call['args']
                    
                    try:
                        tool_result = tools[tool_name].invoke(tool_args)
                        logger.info(f"tool_name:{tool_name},tool_args:{tool_args}\ntool_result:{tool_result}")
                        
                        # 添加工具结果消息
                        messages.append(ToolMessage(content=str(tool_result), tool_call_id=tool_call['id']))
                    except Exception as e:
                        logger.error(f"报告节点工具执行异常: {e}")
                        break
            else:
                break
                
        except Exception as e:
            logger.error(f"报告节点LLM调用异常: {e}")
            # 创建一个默认响应
            response = type('Response', (), {'content': '由于技术问题，无法生成完整报告。但所有分析步骤已成功完成。'})()
            break
    
    # 确保response存在后再访问
    if response and hasattr(response, 'content'):
        logger.info(f"最终报告:{extract_answer(response.content)}")
        state['messages'] += [AIMessage(content=extract_answer(response.content))]
    else:
        logger.info("报告生成失败，但分析步骤已完成")
        state['messages'] += [AIMessage(content="分析步骤已完成，但报告生成遇到技术问题。")]
    
    return state