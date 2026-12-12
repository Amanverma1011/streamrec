FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY streamrec ./streamrec
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=90s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
# Model is trained at startup (~20 s on 1 CPU). In production, load artefacts from the model registry instead.
CMD ["uvicorn", "streamrec.api:app", "--host", "0.0.0.0", "--port", "8000"]
