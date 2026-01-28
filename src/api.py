import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="Twitter Sentiment Analysis API")

# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "model_output")

# Load model and tokenizer
tokenizer = None
model = None

@app.on_event("startup")
def load_model():
    global tokenizer, model
    print(f"Loading model from {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model path {MODEL_PATH} does not exist.")
        # We don't raise error here to allow the container to start even if model is missing (though it will fail /predict)
        return
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    sentiment: str
    confidence: float

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict_sentiment(request: PredictRequest):
    if not request.text or request.text.strip() == "":
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    
    try:
        inputs = tokenizer(request.text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidence, prediction = torch.max(probs, dim=-1)
            
        sentiment_map = {0: "negative", 1: "positive"}
        sentiment = sentiment_map[prediction.item()]
        
        return PredictResponse(
            sentiment=sentiment,
            confidence=float(confidence.item())
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("API_PORT", 8000)))
