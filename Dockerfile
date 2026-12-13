FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY samples ./samples
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app/ui.py --server.address 0.0.0.0 --server.port ${PORT:-8501}"]
