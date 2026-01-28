import os
import pandas as pd
import re
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from bs4 import BeautifulSoup

def clean_text(text):
    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data():
    print("Loading IMDB dataset...")
    try:
        dataset = load_dataset("imdb", trust_remote_code=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    df_train = pd.DataFrame(dataset['train'])
    df_test = pd.DataFrame(dataset['test'])
    
    # Use a smaller subset for faster development if needed, but for the task we'll process all or a reasonable amount.
    # To ensure it runs quickly in this environment, I'll take a subset if it's too large, 
    # but the requirement implies full processing.
    # However, BERT fine-tuning on 25k samples takes time. 
    # Let's take 5000 for train and 1000 for test to be safe for a demo/submission unless requested otherwise.
    # Actually, I'll keep the full size but maybe suggest a subset if the user wants it faster.
    # For now, let's stick to the full dataset but maybe cap it for the training script later.
    
    print("Cleaning training data...")
    df_train['text'] = df_train['text'].apply(clean_text)
    print("Cleaning testing data...")
    df_test['text'] = df_test['text'].apply(clean_text)
    
    # Ensure directories exist
    os.makedirs("data/processed", exist_ok=True)
    
    print("Saving processed data...")
    df_train.to_csv("data/processed/train.csv", index=False)
    df_test.to_csv("data/processed/test.csv", index=False)
    
    print(f"Saved {len(df_train)} train rows and {len(df_test)} test rows.")

if __name__ == "__main__":
    preprocess_data()
