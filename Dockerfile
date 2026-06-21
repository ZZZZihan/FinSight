# HF Spaces (Docker SDK) —— 单进程跑 FastAPI(线程)+ Gradio,端口 7860。
# 推理走 OpenAI 兼容端点(LLM_BACKEND=openai),具体端点/密钥用 Space secrets 注入。
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# 部署默认走 OpenAI 兼容后端;OPENAI_BASE_URL/API_KEY/MODEL_* 在 Space secrets 里配
ENV LLM_BACKEND=openai \
    EMBED_BACKEND=openai \
    PORT=7860

EXPOSE 7860

CMD ["python", "app.py"]
