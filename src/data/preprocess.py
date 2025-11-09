import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from spellchecker import SpellChecker


class TextCleaner:
    
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            import nltk
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))
        
        try:
            self.lemmatizer = WordNetLemmatizer()
        except LookupError:
            import nltk
            nltk.download('wordnet')
            self.lemmatizer = WordNetLemmatizer()
        
        self.spell = SpellChecker()
    
    def clean_text(self, text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        words = text.split()
        
        if remove_stopwords:
            words = [w for w in words if w not in self.stop_words]
        
        if lemmatize:
            words = [self.lemmatizer.lemmatize(w) for w in words]
        
        return ' '.join(words)
    
    def correct_spelling(self, text: str) -> str:
        if pd.isna(text):
            return ""
        
        words = str(text).lower().split()
        corrected = []
        
        for word in words:
            if word not in self.spell:
                correction = self.spell.correction(word)
                corrected.append(correction if correction else word)
            else:
                corrected.append(word)
        
        return ' '.join(corrected)


class DataPreprocessor:
    
    def __init__(self, config: dict):
        self.config = config
        self.text_cleaner = TextCleaner()
    
    def preprocess_products(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['description'].fillna('No description available', inplace=True)
        df['rating'].fillna(df['rating'].median(), inplace=True)
        df['num_reviews'].fillna(0, inplace=True)
        
        print("Cleaning text...")
        df['name_cleaned'] = df['name'].apply(
            lambda x: self.text_cleaner.clean_text(x, remove_stopwords=False, lemmatize=False)
        )
        df['description_cleaned'] = df['description'].apply(
            lambda x: self.text_cleaner.clean_text(x)
        )
        
        df['text_for_embedding'] = df['name'] + ' ' + df['description']
        df['text_cleaned_for_embedding'] = df['name_cleaned'] + ' ' + df['description_cleaned']
        
        price_bins = self.config['features']['price_bins']
        price_labels = self.config['features']['price_labels']
        df['price_category'] = pd.cut(df['price'], bins=price_bins, labels=price_labels)
        
        df['created_date'] = pd.to_datetime(df['created_date'])
        df['product_age_days'] = (pd.Timestamp.now() - df['created_date']).dt.days
        
        return df
    
    def preprocess_users(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['age'].fillna(df['age'].median(), inplace=True)
        df['gender'].fillna('Other', inplace=True)
        df['signup_date'] = pd.to_datetime(df['signup_date'])
        
        df['age_group'] = pd.cut(
            df['age'], 
            bins=[0, 25, 35, 45, 55, 100],
            labels=['18-25', '26-35', '36-45', '46-55', '55+']
        )
        return df
    
    def preprocess_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.drop_duplicates(subset=['user_id', 'product_id', 'event_type', 'timestamp'], inplace=True)
        df.sort_values('timestamp', inplace=True)
        
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        
        if 'search_query' in df.columns:
            df['search_query_cleaned'] = df['search_query'].apply(
                lambda x: self.text_cleaner.clean_text(x, remove_stopwords=False) if pd.notna(x) else ''
            )
        return df
    
    def preprocess_queries(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['query_text_cleaned'] = df['query_text'].apply(
            lambda x: self.text_cleaner.clean_text(x, remove_stopwords=False)
        )
        df['query_text_corrected'] = df['query_text'].apply(self.text_cleaner.correct_spelling)
        df['query_length'] = df['query_text'].str.split().str.len()
        return df
    
    def preprocess_all(self, products_df: pd.DataFrame, users_df: pd.DataFrame,
                      interactions_df: pd.DataFrame, queries_df: pd.DataFrame,
                      save: bool = True) -> tuple:
        print("Preprocessing products...")
        products_df = self.preprocess_products(products_df)
        
        print("Preprocessing users...")
        users_df = self.preprocess_users(users_df)
        
        print("Preprocessing interactions...")
        interactions_df = self.preprocess_interactions(interactions_df)
        
        print("Preprocessing queries...")
        queries_df = self.preprocess_queries(queries_df)
        
        if save:
            from pathlib import Path
            processed_dir = Path(self.config['data']['processed_dir'])
            processed_dir.mkdir(parents=True, exist_ok=True)
            
            products_df.to_csv(processed_dir / 'products_processed.csv', index=False)
            users_df.to_csv(processed_dir / 'users_processed.csv', index=False)
            interactions_df.to_csv(processed_dir / 'interactions_processed.csv', index=False)
            queries_df.to_csv(processed_dir / 'queries_processed.csv', index=False)
            print(f"Saved to {processed_dir}")
        
        return products_df, users_df, interactions_df, queries_df
