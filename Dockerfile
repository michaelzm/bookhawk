FROM python:3.12-slim
RUN pip install --no-cache-dir pillow==11.0.0 pillow-heif==0.20.0
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 BOOKHAWK_DATA=/data
WORKDIR /app
COPY app/ /app/
RUN mkdir -p /data && chown 1000:1000 /data
USER 1000:1000
VOLUME /data
EXPOSE 8100 8101
HEALTHCHECK --interval=60s --timeout=5s --start-period=10s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8100/api/ping', timeout=4)"]
CMD ["python", "main.py"]
