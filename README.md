# CloudBridge 多模态客服智能体

本项目用于“具有多模态能力的客服智能体设计大赛”初赛提交，提供离线可运行的 RAG 客服 Agent、标准 RESTful `/chat` 接口、批量生成答题 CSV 工具、技术文档和验证报告。

## 运行环境

- Python 3.10 或更高版本
- 无强制第三方依赖，默认使用 Python 标准库运行

## 数据放置

将赛事数据文件夹放在桌面，文件夹内包含：

- `KownledgeBase.zip`
- `question_public.csv`
- `submission_example.csv`

程序会自动发现包含这三个文件的桌面目录。

## 启动 API

```powershell
cd C:\Users\ZYN15\Documents\机器学习课设\cloudbridge_agent
python app.py
```

健康检查：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

多模态对话接口：

```powershell
$headers = @{ Authorization = "Bearer sk_customer_20260304" }
$body = '{"session_id":"demo","question":"我的DCB107电钻指示灯闪烁是什么意思？","images":[]}'
Invoke-RestMethod http://127.0.0.1:8000/chat -Method Post -Headers $headers -ContentType "application/json; charset=utf-8" -Body $body
```

`/chat` 成功响应遵循赛题接口规范：

```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "answer": "智能体答案",
    "session_id": "kf_session_xxx",
    "timestamp": 1741008000
  }
}
```

## 生成初赛提交文件

```powershell
cd C:\Users\ZYN15\Documents\机器学习课设\cloudbridge_agent
python generate_submission.py
```

输出文件：

```text
outputs/submission.csv
```

## 核心模块

- `cloudbridge/data.py`：赛题 CSV 读取、乱码修复、多问题拆分
- `cloudbridge/rag.py`：说明书知识库切片、关键词与字符片段混合检索
- `cloudbridge/agent.py`：客服答复生成、证据引用、配图标记、低置信度提示
- `app.py`：RESTful API 服务，包含 `/chat` 和 `/health`
- `generate_submission.py`：批量读取公开问题并生成提交 CSV

## 幻觉抑制策略

系统只根据检索到的手册片段组织答案；当检索置信度较低时，会明确提示“当前知识库中缺少明确依据”，避免编造保修、赔付和安全操作结论。回答会附带来源手册，方便人工复核。
