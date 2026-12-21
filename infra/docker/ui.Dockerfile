FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 API_URL=http://api:8000
WORKDIR /app
COPY infra/requirements/ui.txt requirements.txt
RUN pip install -r requirements.txt
COPY src/ui/ ui/
RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
