import os
import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

def batch_predict(input_file, output_file, model_path):
    print(f"Loading model from {model_path}...")
    if not os.path.exists(model_path):
        print(f"Error: Model path {model_path} does not exist.")
        return
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    print(f"Loading input data from {input_file}...")
    df = pd.read_csv(input_file)
    
    if 'text' not in df.columns:
        print("Error: Input CSV must contain a 'text' column.")
        return
    
    sentiments = []
    confidences = []
    
    sentiment_map = {0: "negative", 1: "positive"}
    
    print("Running predictions...")
    for text in tqdm(df['text']):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidence, prediction = torch.max(probs, dim=-1)
            
        sentiments.append(sentiment_map[prediction.item()])
        confidences.append(float(confidence.item()))
    
    df['predicted_sentiment'] = sentiments
    df['confidence'] = confidences
    
    print(f"Saving results to {output_file}...")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print("Batch prediction complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch prediction for sentiment analysis.")
    parser.add_argument("--input-file", type=str, required=True, help="Path to input CSV file.")
    parser.add_argument("--output-file", type=str, required=True, help="Path to output CSV file.")
    parser.add_argument("--model-path", type=str, default="model_output", help="Path to model artifacts.")
    
    args = parser.parse_args()
    batch_predict(args.input_file, args.output_file, args.model_path)
