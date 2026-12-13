# The container execute_python runs in. Stdlib server plus the data
# libraries people actually ask for; nothing from NOVA beyond runner.py.
FROM python:3.13-slim

RUN pip install --no-cache-dir numpy pandas matplotlib openpyxl scipy \
 && useradd --create-home --uid 10001 sandbox

WORKDIR /app
COPY runner.py server.py ./

USER sandbox
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"

CMD ["python", "-u", "server.py"]
