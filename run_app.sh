#!/bin/bash
# Build the image and start the dashboard on http://localhost:8501
set -e

echo "🏗️ Building the image..."
docker build -t alpha-dominator .

echo "🚀 Launching The Alpha Dominator..."
docker run --rm --dns 8.8.8.8 -p 127.0.0.1:8501:8501 alpha-dominator
