# Use a lightweight Python base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy all files into container
COPY . /app

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose the FastAPI port
EXPOSE 7860

# Command to start FastAPI
CMD ["uvicorn", "project.main:app", "--host", "0.0.0.0", "--port", "7860"]
