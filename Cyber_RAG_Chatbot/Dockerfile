# 1. Start with a modern Linux + Python 3.12 environment
FROM python:3.12-slim

# 2. Hugging Face requires us to create a non-root user for security
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

# 3. Set the working directory inside the container
WORKDIR /home/user/app

# 4. Copy your requirements and install the heavy AI libraries
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the rest of your backend and frontend files
COPY --chown=user . .

# 6. Expose the port Hugging Face uses for web traffic
EXPOSE 7860

# 7. Start the FastAPI Matrix on the exposed port
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]