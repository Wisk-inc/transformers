# The runner in a container. It starts the tasks' own containers through the Docker of the machine it runs on:
#   docker build -t trainops-bench .
#   docker run --rm -v /var/run/docker.sock:/var/run/docker.sock trainops-bench verify
FROM python:3.12-slim
COPY --from=docker:27-cli /usr/local/bin/docker /usr/local/bin/docker
WORKDIR /bench
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY tasks ./tasks
RUN pip install --no-cache-dir ".[agent]"
ENTRYPOINT ["trainops-bench"]
CMD ["list"]
