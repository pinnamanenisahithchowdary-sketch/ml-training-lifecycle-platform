FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY ml_lifecycle ./ml_lifecycle
COPY tests ./tests

# Stdlib-only core: no dependency installation needed.
RUN python -m unittest discover -s tests -v

ENTRYPOINT ["python", "-m", "ml_lifecycle"]
CMD ["demo"]
