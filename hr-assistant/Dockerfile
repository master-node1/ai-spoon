# Builds one image that can run both the chat page and ingest.py.
# It has two stages: the first installs the Python packages, and the second
# copies only the result, so pip's leftovers don't end up in the final image.

# ---------- Stage 1: install the packages ----------
FROM python:3.13-slim AS builder
WORKDIR /app
# Copy only requirements.txt first. Docker then reuses this slow step until the file changes.
COPY requirements.txt .
# --prefix puts the packages in one folder, which stage 2 can copy.
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- Stage 2: the image that runs ----------
FROM python:3.13-slim AS runner
# Run as a normal user instead of root, so a break-in could do less harm.
RUN useradd --create-home app
WORKDIR /app
COPY --from=builder /install /usr/local
# Copy the code last, because it changes most often.
COPY *.py ./
COPY policies ./policies
# The embedding model is downloaded to this folder. Create it now, so that "app" owns it.
RUN mkdir -p /home/app/.cache/fastembed && chown -R app:app /home/app/.cache
USER app

# Show print() output right away, turn off Streamlit's usage statistics, and tell llm.py
# that it runs in Docker.
ENV PYTHONUNBUFFERED=1 \
    RUNNING_IN_DOCKER=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501
# 0.0.0.0 accepts connections from outside the container. headless doesn't try to open a browser.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
