FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY agent agent
COPY docs docs
RUN useradd --create-home app && chown app /app
USER app
ENV LLM_BASE_URL=http://host.docker.internal:11434/v1
EXPOSE 8000
CMD ["uvicorn", "agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
