# Gunakan image Python 3.12 slim
FROM python:3.12-slim

# Variabel lingkungan untuk Python, path NLTK global, cache SQLite lemmatizer,
# serta pembatas arena memori glibc (MALLOC_ARENA_MAX=2) & LOW_MEMORY_MODE untuk Render 512MB
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2 \
    LOW_MEMORY_MODE=1 \
    WEB_CONCURRENCY=1 \
    NLTK_DATA=/usr/share/nltk_data \
    HF_HOME=/usr/share/huggingface \
    LEMMA_DB_PATH=/usr/share/nlp_id_cache/lemma_dict.sqlite

# Mengatur direktori kerja di dalam kontainer
WORKDIR /app

# Menyalin dan menginstal dependensi
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Mengunduh hanya korpus stopwords NLTK (tanpa WordNet ~141MB & tanpa RandomForest PosTag ~410MB)
RUN python -c "import nltk; nltk.download('stopwords', download_dir='/usr/share/nltk_data')"

# Membuat user standar UID 1000 & direktori cache
RUN mkdir -p /usr/share/nlp_id_cache /usr/share/huggingface && \
    useradd -m -u 1000 user && \
    chown -R user:user /app /usr/share/huggingface /usr/share/nlp_id_cache

# Menyalin seluruh kode dengan hak kepemilikan user 1000
COPY --chown=user:user . .

# Pra-bangun database SQLite lemma_dict saat build agar runtime hemat ~95MB RAM dan startup cepat
RUN python -m nlp_pipeline.sqlite_lemmatizer && \
    chown -R user:user /usr/share/nlp_id_cache

USER user

# Membuka port 10000 (Port standar Render Web Service)
EXPOSE 10000

# Menjalankan Uvicorn 1 worker hemat memori (~155-240MB RAM pada beban penuh, aman di Render 512MB)
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --timeout-keep-alive 5"]
