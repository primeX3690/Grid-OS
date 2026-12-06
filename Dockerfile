FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs /etc/gridos
RUN pip install --no-cache-dir ".[api]" \
 && useradd --system --uid 10001 --home /data --shell /usr/sbin/nologin gridos && mkdir /data && chown gridos /data
USER gridos
ENV GRIDOS_LEDGER=/data/ledger.json GRIDOS_USERS=/data/users.json GRIDOS_AUTH=strict
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=4s --retries=4 CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3).status == 200 else 1)"
CMD ["gridos", "serve", "--port", "8080"]
