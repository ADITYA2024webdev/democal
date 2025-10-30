# DemoCal Deployment Guide

This guide covers deploying DemoCal to various production environments.

## 🐳 Docker Deployment

### Build Docker Image

Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p logs models/weights data/nutrition_db

# Expose ports
EXPOSE 8000 8501

# Default command (can be overridden)
CMD ["python", "scripts/run_api.py"]
```

Create `docker-compose.yml`:
```yaml
version: '3.8'

services:
  democal-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
      - ./logs:/app/logs
    environment:
      - API_HOST=0.0.0.0
      - API_PORT=8000
    command: python scripts/run_api.py
    
  democal-app:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    command: streamlit run app.py --server.address 0.0.0.0 --server.port 8501
    
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - democal-api
      - democal-app
```

### Build and Run
```bash
# Build image
docker build -t democal:latest .

# Run with docker-compose
docker-compose up -d

# Check status
docker-compose ps
```

## ☁️ Cloud Deployment

### AWS Deployment

#### Using AWS ECS

1. **Create ECR Repository:**
```bash
aws ecr create-repository --repository-name democal
```

2. **Build and Push Image:**
```bash
# Get login token
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-west-2.amazonaws.com

# Tag and push
docker tag democal:latest <account-id>.dkr.ecr.us-west-2.amazonaws.com/democal:latest
docker push <account-id>.dkr.ecr.us-west-2.amazonaws.com/democal:latest
```

3. **Create ECS Task Definition:**
```json
{
  "family": "democal-task",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "2048",
  "executionRoleArn": "arn:aws:iam::<account-id>:role/ecsTaskExecutionRole",
  "containerDefinitions": [
    {
      "name": "democal-api",
      "image": "<account-id>.dkr.ecr.us-west-2.amazonaws.com/democal:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        {
          "name": "API_HOST",
          "value": "0.0.0.0"
        },
        {
          "name": "API_PORT",
          "value": "8000"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/democal",
          "awslogs-region": "us-west-2",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
```

#### Using AWS Lambda (Serverless)

Create `serverless.yml`:
```yaml
service: democal-serverless

provider:
  name: aws
  runtime: python3.9
  region: us-west-2
  timeout: 30
  memorySize: 3008

functions:
  predict:
    handler: lambda_handler.predict
    events:
      - http:
          path: predict
          method: post
          cors: true
    layers:
      - arn:aws:lambda:us-west-2:123456789012:layer:tensorflow:1

plugins:
  - serverless-python-requirements
```

### Google Cloud Platform

#### Using Cloud Run

1. **Build and Deploy:**
```bash
# Build image
gcloud builds submit --tag gcr.io/PROJECT-ID/democal

# Deploy to Cloud Run
gcloud run deploy democal \
  --image gcr.io/PROJECT-ID/democal \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2
```

2. **Auto-scaling Configuration:**
```bash
gcloud run services update democal \
  --min-instances 1 \
  --max-instances 10 \
  --concurrency 80
```

### Microsoft Azure

#### Using Container Instances

```bash
# Create resource group
az group create --name democal-rg --location eastus

# Create container instance
az container create \
  --resource-group democal-rg \
  --name democal-container \
  --image democal:latest \
  --cpu 2 \
  --memory 4 \
  --ports 8000 \
  --environment-variables API_HOST=0.0.0.0 API_PORT=8000
```

## 🔧 Production Configuration

### Environment Variables

Create `.env.production`:
```bash
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
SECRET_KEY=your-production-secret-key

# Database Configuration
DATABASE_URL=postgresql://user:pass@host:port/db

# Model Configuration
MODEL_PATH=/app/models
CLASSIFICATION_MODEL=classification/food_classifier.h5
NUTRITION_MODEL=regression/nutrition_regressor.h5

# Logging
LOG_LEVEL=INFO
LOG_FILE=/app/logs/democal.log

# Security
ALLOWED_HOSTS=yourdomain.com,api.yourdomain.com
CORS_ORIGINS=https://yourdomain.com

# Performance
MAX_WORKERS=4
WORKER_TIMEOUT=30
MAX_FILE_SIZE=10485760
```

### Nginx Configuration

Create `nginx.conf`:
```nginx
events {
    worker_connections 1024;
}

http {
    upstream democal_api {
        server democal-api:8000;
    }
    
    upstream democal_app {
        server democal-app:8501;
    }
    
    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;
    
    server {
        listen 80;
        server_name yourdomain.com;
        return 301 https://$server_name$request_uri;
    }
    
    server {
        listen 443 ssl http2;
        server_name yourdomain.com;
        
        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;
        
        # Security headers
        add_header X-Frame-Options DENY;
        add_header X-Content-Type-Options nosniff;
        add_header X-XSS-Protection "1; mode=block";
        
        # API routes
        location /api/ {
            limit_req zone=api burst=20 nodelay;
            proxy_pass http://democal_api;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # File upload settings
            client_max_body_size 10M;
            proxy_read_timeout 60s;
        }
        
        # Streamlit app
        location / {
            proxy_pass http://democal_app;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # WebSocket support for Streamlit
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection "upgrade";
        }
        
        # Health check
        location /health {
            proxy_pass http://democal_api/health;
        }
    }
}
```

## 📊 Monitoring and Logging

### Application Monitoring

#### Prometheus Configuration

Create `prometheus.yml`:
```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'democal-api'
    static_configs:
      - targets: ['democal-api:8000']
    metrics_path: '/metrics'
```

#### Grafana Dashboard

Key metrics to monitor:
- Request rate and response time
- Error rate and status codes
- Model inference time
- Memory and CPU usage
- File upload sizes

### Centralized Logging

#### ELK Stack Configuration

Create `docker-compose.logging.yml`:
```yaml
version: '3.8'

services:
  elasticsearch:
    image: docker.elastic.co/elasticsearch/elasticsearch:7.14.0
    environment:
      - discovery.type=single-node
    ports:
      - "9200:9200"
    
  logstash:
    image: docker.elastic.co/logstash/logstash:7.14.0
    volumes:
      - ./logstash.conf:/usr/share/logstash/pipeline/logstash.conf
    ports:
      - "5000:5000"
    
  kibana:
    image: docker.elastic.co/kibana/kibana:7.14.0
    ports:
      - "5601:5601"
    environment:
      - ELASTICSEARCH_HOSTS=http://elasticsearch:9200
```

## 🔒 Security Best Practices

### SSL/TLS Configuration

1. **Obtain SSL Certificate:**
```bash
# Using Let's Encrypt
certbot certonly --webroot -w /var/www/html -d yourdomain.com
```

2. **Configure SSL in Nginx:**
```nginx
ssl_protocols TLSv1.2 TLSv1.3;
ssl_ciphers ECDHE-RSA-AES256-GCM-SHA512:DHE-RSA-AES256-GCM-SHA512;
ssl_prefer_server_ciphers off;
ssl_session_cache shared:SSL:10m;
```

### API Security

1. **Rate Limiting:**
```python
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(
    app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)

@app.route('/api/v1/predict')
@limiter.limit("10 per minute")
def predict():
    # Implementation
```

2. **Input Validation:**
```python
from werkzeug.utils import secure_filename
import magic

def validate_image(file):
    # Check file size
    if len(file.read()) > MAX_FILE_SIZE:
        raise ValueError("File too large")
    
    file.seek(0)
    
    # Check file type
    mime_type = magic.from_buffer(file.read(1024), mime=True)
    if mime_type not in ALLOWED_MIME_TYPES:
        raise ValueError("Invalid file type")
    
    file.seek(0)
    return True
```

## 🚀 Performance Optimization

### Model Optimization

1. **TensorFlow Lite Conversion:**
```python
import tensorflow as tf

# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_saved_model('models/classification/')
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Save optimized model
with open('models/classification_optimized.tflite', 'wb') as f:
    f.write(tflite_model)
```

2. **Model Quantization:**
```python
# Post-training quantization
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

### Caching Strategy

```python
from flask_caching import Cache

cache = Cache(app, config={'CACHE_TYPE': 'redis'})

@app.route('/api/v1/predict')
@cache.memoize(timeout=300)  # Cache for 5 minutes
def predict_cached(image_hash, portion_weight):
    # Implementation
```

## 📈 Scaling Strategies

### Horizontal Scaling

1. **Load Balancer Configuration:**
```yaml
# docker-compose.scale.yml
version: '3.8'

services:
  democal-api:
    build: .
    deploy:
      replicas: 3
    environment:
      - API_HOST=0.0.0.0
      - API_PORT=8000
      
  load-balancer:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx-lb.conf:/etc/nginx/nginx.conf
    depends_on:
      - democal-api
```

2. **Auto-scaling with Kubernetes:**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: democal-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: democal-api
  template:
    metadata:
      labels:
        app: democal-api
    spec:
      containers:
      - name: democal-api
        image: democal:latest
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: democal-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: democal-api
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

## 🔄 CI/CD Pipeline

### GitHub Actions

Create `.github/workflows/deploy.yml`:
```yaml
name: Deploy to Production

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Run tests
      run: |
        python scripts/run_tests.py
        
  deploy:
    needs: test
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Deploy to AWS ECS
      run: |
        # Deployment script
        aws ecs update-service --cluster democal --service democal-api --force-new-deployment
```

This deployment guide provides comprehensive instructions for deploying DemoCal in various production environments with proper security, monitoring, and scaling considerations.
