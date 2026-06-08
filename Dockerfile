FROM python:3.11-slim

WORKDIR /app

# Install system dependencies needed for some Python packages (like building wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and app
COPY src/ /app/src/
COPY app/ /app/app/
COPY models/ /app/models/

# Expose Streamlit port
EXPOSE 8501

# Run the Streamlit application
CMD ["streamlit", "run", "app/main.py", "--server.address", "0.0.0.0"]
