
# 1. Use an official Python runtime
FROM python:3.13.16

# 2. Set working directory
WORKDIR /Agentic_rag_on_pfizer_documents

# 3. Prevent Python from creating bytecode files
ENV PYTHONDONTWRITEBYTECODE=1

# 4. Ensure logs appear immediately
ENV PYTHONUNBUFFERED=1

# 5. Copy dependency file
COPY requirements.txt .

# 6. Install dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 7. Copy application source code
COPY . .

# 8. Expose FastAPI port
EXPOSE 8000

# 9. Start FastAPI
CMD ["python", "-m", "uvicorn", "src.routers.query_results:query_router", "--host", "0.0.0.0", "--port", "8000"]
