FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    postgresql-client \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements & Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Verifikasi instalasi Streamlit
RUN streamlit --version

# Copy seluruh codingan (folder scripts)
COPY scripts/ /app/scripts/

# Create directories
RUN mkdir -p /app/output /app/logs /app/data

# Environment Variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Expose port default Streamlit
EXPOSE 8501

# JALANKAN STREAMLIT DASHBOARD SEBAGAI MAIN APPLICATION
CMD ["streamlit", "run", "scripts/streamlit_dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
