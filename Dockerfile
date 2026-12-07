FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p data/raw data/processed data/iot models outputs

# The build fetches real data from Open-Meteo, so it needs outbound internet.
# Behind a restrictive network, run the three scripts once outside Docker and
# mount data/ and models/ in instead:
#   docker run -p 8000:8000 -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" flash-ews
RUN python src/fetch_hilly.py \
 && python src/prepare_flash.py \
 && python src/train_flash.py

EXPOSE 8000
WORKDIR /app/src
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
