FROM python:3.14.7-slim-bookworm
WORKDIR /clothes_cv
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-build-isolation --no-deps -e . && pip install --no-cache-dir pytest
COPY . .
