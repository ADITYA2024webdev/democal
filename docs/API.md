# DemoCal API Documentation

The DemoCal API provides endpoints for food image analysis, nutrition estimation, and food database queries.

## 🌐 Base URL

```
http://localhost:8000
```

## 📋 Authentication

Currently, the API does not require authentication. In production, implement appropriate authentication mechanisms.

## 📊 Response Format

All API responses follow this format:

```json
{
  "success": true,
  "data": { ... },
  "metadata": { ... }
}
```

Error responses:
```json
{
  "error": "Error type",
  "message": "Detailed error message"
}
```

## 🔍 Endpoints

### Health Check

Check API health status.

**Endpoint:** `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "service": "DemoCal API",
  "version": "1.0.0"
}
```

### Root Information

Get API information and available endpoints.

**Endpoint:** `GET /`

**Response:**
```json
{
  "message": "Welcome to DemoCal API",
  "version": "1.0.0",
  "endpoints": {
    "health": "/health",
    "api": "/api/v1",
    "predict": "/api/v1/predict",
    "batch_predict": "/api/v1/batch_predict",
    "search_food": "/api/v1/search_food",
    "nutrition_info": "/api/v1/nutrition_info"
  }
}
```

## 🍎 Food Analysis Endpoints

### Single Image Prediction

Analyze a single food image for nutrition estimation.

**Endpoint:** `POST /api/v1/predict`

**Content-Type:** `multipart/form-data` or `application/json`

#### Form Data Request

**Parameters:**
- `image` (file, required): Food image file
- `portion_weight` (float, optional): Weight in grams (default: 100)
- `top_k` (int, optional): Number of top predictions (default: 1)

**Example:**
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "image=@food_image.jpg" \
  -F "portion_weight=150"
```

#### JSON Request

**Parameters:**
- `image_data` (string, required): Base64 encoded image
- `portion_weight` (float, optional): Weight in grams (default: 100)
- `top_k` (int, optional): Number of top predictions (default: 1)

**Example:**
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...",
    "portion_weight": 150,
    "top_k": 1
  }'
```

**Response:**
```json
{
  "success": true,
  "data": {
    "predicted_class_index": 0,
    "predicted_class_name": "apple",
    "confidence": 0.85,
    "nutrition": {
      "calories_per_100g": 52.0,
      "protein_per_100g": 0.3,
      "fat_per_100g": 0.2,
      "carbs_per_100g": 14.0
    },
    "portion_nutrition": {
      "weight_grams": 150.0,
      "calories": 78.0,
      "protein": 0.45,
      "fat": 0.3,
      "carbs": 21.0
    },
    "high_confidence": true,
    "pipeline_info": {
      "confidence_threshold": 0.7,
      "portion_weight": 150.0,
      "model_status": "loaded"
    }
  },
  "metadata": {
    "portion_weight": 150.0,
    "top_k": 1,
    "model_version": "1.0.0"
  }
}
```

### Batch Image Prediction

Analyze multiple food images at once.

**Endpoint:** `POST /api/v1/batch_predict`

**Content-Type:** `multipart/form-data`

**Parameters:**
- `images` (files, required): Multiple food image files
- `portion_weights` (string, optional): Comma-separated weights (e.g., "100,150,200")

**Example:**
```bash
curl -X POST http://localhost:8000/api/v1/batch_predict \
  -F "images=@image1.jpg" \
  -F "images=@image2.jpg" \
  -F "portion_weights=100,150"
```

**Response:**
```json
{
  "success": true,
  "data": [
    {
      "batch_index": 0,
      "predicted_class_name": "apple",
      "confidence": 0.85,
      "nutrition": { ... },
      "portion_nutrition": { ... }
    },
    {
      "batch_index": 1,
      "predicted_class_name": "banana",
      "confidence": 0.92,
      "nutrition": { ... },
      "portion_nutrition": { ... }
    }
  ],
  "metadata": {
    "batch_size": 2,
    "portion_weights": [100, 150],
    "model_version": "1.0.0"
  }
}
```

## 🔍 Food Database Endpoints

### Search Foods

Search for food items in the nutrition database.

**Endpoint:** `GET /api/v1/search_food`

**Parameters:**
- `q` (string, required): Search query
- `limit` (int, optional): Maximum results (default: 10, max: 50)

**Example:**
```bash
curl "http://localhost:8000/api/v1/search_food?q=apple&limit=5"
```

**Response:**
```json
{
  "success": true,
  "data": [
    {
      "name": "apple",
      "category": "fruits",
      "calories_per_100g": 52.0,
      "protein_per_100g": 0.3,
      "fat_per_100g": 0.2,
      "carbs_per_100g": 14.0
    },
    {
      "name": "apple_pie",
      "category": "desserts",
      "calories_per_100g": 237.0,
      "protein_per_100g": 2.4,
      "fat_per_100g": 11.0,
      "carbs_per_100g": 34.0
    }
  ],
  "metadata": {
    "query": "apple",
    "limit": 5,
    "result_count": 2
  }
}
```

### Get Nutrition Information

Get detailed nutrition information for a specific food.

**Endpoint:** `GET /api/v1/nutrition_info`

**Parameters:**
- `food_name` (string, required): Name of the food
- `weight` (float, optional): Weight in grams (default: 100)

**Example:**
```bash
curl "http://localhost:8000/api/v1/nutrition_info?food_name=apple&weight=150"
```

**Response:**
```json
{
  "success": true,
  "data": {
    "food_name": "apple",
    "weight_grams": 150.0,
    "calories": 78.0,
    "protein": 0.45,
    "fat": 0.3,
    "carbs": 21.0,
    "fiber": 3.6,
    "sugar": 15.6,
    "sodium": 1.5
  },
  "metadata": {
    "food_name": "apple",
    "weight": 150.0
  }
}
```

## 📊 System Endpoints

### API Status

Get API and model status information.

**Endpoint:** `GET /api/v1/status`

**Response:**
```json
{
  "success": true,
  "data": {
    "api_status": "running",
    "model_status": "loaded",
    "version": "1.0.0",
    "supported_formats": ["jpg", "jpeg", "png", "bmp"],
    "max_file_size": 10485760,
    "features": [
      "single_image_prediction",
      "batch_prediction",
      "food_search",
      "nutrition_lookup"
    ]
  }
}
```

## ❌ Error Codes

| Code | Error Type | Description |
|------|------------|-------------|
| 400 | Bad Request | Invalid request data or parameters |
| 404 | Not Found | Resource not found |
| 413 | Payload Too Large | File size exceeds limit |
| 500 | Internal Server Error | Server processing error |

### Error Response Examples

**400 Bad Request:**
```json
{
  "error": "Invalid input",
  "message": "No image provided"
}
```

**404 Not Found:**
```json
{
  "error": "Food not found",
  "message": "No nutrition information found for \"unknown_food\""
}
```

**413 Payload Too Large:**
```json
{
  "error": "File too large",
  "message": "File size exceeds maximum allowed size of 10485760 bytes"
}
```

## 📝 Usage Examples

### Python Client

```python
import requests
import base64

# Single image prediction
def predict_food(image_path, portion_weight=100):
    with open(image_path, 'rb') as f:
        response = requests.post(
            'http://localhost:8000/api/v1/predict',
            files={'image': f},
            data={'portion_weight': portion_weight}
        )
    return response.json()

# Base64 image prediction
def predict_food_base64(image_path, portion_weight=100):
    with open(image_path, 'rb') as f:
        image_data = base64.b64encode(f.read()).decode()
    
    response = requests.post(
        'http://localhost:8000/api/v1/predict',
        json={
            'image_data': f'data:image/jpeg;base64,{image_data}',
            'portion_weight': portion_weight
        }
    )
    return response.json()

# Search foods
def search_foods(query, limit=10):
    response = requests.get(
        f'http://localhost:8000/api/v1/search_food',
        params={'q': query, 'limit': limit}
    )
    return response.json()

# Get nutrition info
def get_nutrition(food_name, weight=100):
    response = requests.get(
        f'http://localhost:8000/api/v1/nutrition_info',
        params={'food_name': food_name, 'weight': weight}
    )
    return response.json()
```

### JavaScript Client

```javascript
// Single image prediction
async function predictFood(imageFile, portionWeight = 100) {
    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('portion_weight', portionWeight);
    
    const response = await fetch('http://localhost:8000/api/v1/predict', {
        method: 'POST',
        body: formData
    });
    
    return await response.json();
}

// Search foods
async function searchFoods(query, limit = 10) {
    const response = await fetch(
        `http://localhost:8000/api/v1/search_food?q=${query}&limit=${limit}`
    );
    return await response.json();
}
```

## 🔧 Configuration

### File Size Limits
- Maximum file size: 10MB per image
- Supported formats: JPG, JPEG, PNG, BMP
- Batch limit: 10 images per request

### Rate Limiting
Currently no rate limiting is implemented. In production, consider implementing:
- Request rate limits per IP
- File upload limits per user
- API key-based quotas

## 🚀 Production Considerations

### Security
- Implement HTTPS
- Add authentication/authorization
- Validate and sanitize all inputs
- Implement rate limiting
- Use secure file upload handling

### Performance
- Implement caching for frequent requests
- Use CDN for static assets
- Optimize model loading and inference
- Consider horizontal scaling

### Monitoring
- Add request logging
- Implement health checks
- Monitor response times
- Track error rates
- Set up alerting
