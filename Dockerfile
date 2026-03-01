FROM python:3.10-slim

# Install PostGIS/Geo system dependencies needed for Geopandas and Celery
RUN apt-get update && apt-get install -y \
    gdal-bin \
    libgdal-dev \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip and install standard DS libraries
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the entire Enterprise Architecture
COPY . /app/

# Entrypoint is defined dynamically by Docker Compose
CMD ["uvicorn", "satellite_insight_engine.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
