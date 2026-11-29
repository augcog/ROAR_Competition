FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-numpy && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
ENV OPENBLAS_NUM_THREADS=1
CMD ["python3", "-u", "shadow.py"]
