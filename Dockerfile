FROM rust:1.90-bookworm AS build
WORKDIR /app
COPY Cargo.toml ./
COPY src ./src
COPY web ./web
RUN cargo build --release
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /app/target/release/health_edu_ai /usr/local/bin/health_edu_ai
COPY web ./web
EXPOSE 80 8080
CMD ["health_edu_ai"]


