FROM python:3.11-slim

WORKDIR /app
COPY project/models/teacher_oversized.onnx /app/project/models/teacher_oversized.onnx
COPY Lab_10/app.py /app/Lab_10/app.py
COPY Lab_10/src /app/Lab_10/src

RUN pip install --no-cache-dir fastapi uvicorn onnxruntime numpy pydantic

EXPOSE 8000
CMD ["uvicorn", "Lab_10.app:app", "--host", "0.0.0.0", "--port", "8000"]
