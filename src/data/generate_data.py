import pandas as pd
import numpy as np
from typing import Tuple
from datetime import datetime, timedelta
import random


class ProductDataGenerator:
    
    CATEGORIES = {
        'Electronics': ['Smartphones', 'Laptops', 'Headphones', 'Cameras', 'Tablets', 'Smartwatches'],
        'Clothing': ['Men\'s Wear', 'Women\'s Wear', 'Kids\' Wear', 'Shoes', 'Accessories'],
        'Home & Kitchen': ['Furniture', 'Cookware', 'Bedding', 'Decor', 'Appliances'],
        'Sports': ['Fitness Equipment', 'Outdoor Gear', 'Athletic Wear', 'Sports Accessories'],
        'Beauty': ['Skincare', 'Makeup', 'Hair Care', 'Fragrances', 'Personal Care'],
        'Books': ['Fiction', 'Non-Fiction', 'Educational', 'Children\'s Books'],
        'Toys': ['Action Figures', 'Board Games', 'Educational Toys', 'Dolls'],
        'Groceries': ['Snacks', 'Beverages', 'Organic Foods', 'Pantry Staples']
    }
    
    BRANDS = {
        'Electronics': ['TechPro', 'ElectroMax', 'DigitalHub', 'SmartGear', 'InnovateTech'],
        'Clothing': ['StyleCo', 'FashionHub', 'TrendWear', 'UrbanStyle', 'ComfortFit'],
        'Home & Kitchen': ['HomeEssentials', 'KitchenPro', 'CozyLiving', 'ModernHome'],
        'Sports': ['ActiveLife', 'SportsPro', 'FitGear', 'OutdoorMax'],
        'Beauty': ['GlowBeauty', 'PureEssence', 'LuxeBeauty', 'NaturalGlow'],
        'Books': ['ReadMore Publishing', 'BookWorld', 'ClassicPress'],
        'Toys': ['FunTime', 'PlayMakers', 'KidJoy'],
        'Groceries': ['FreshChoice', 'OrganicPure', 'HealthyBites']
    }
    
    PRODUCT_ADJECTIVES = ['Premium', 'Professional', 'Deluxe', 'Classic', 'Modern', 
                          'Ultra', 'Pro', 'Advanced', 'Essential', 'Smart']
    
    def __init__(self, num_products: int = 10000, random_state: int = 42):
        self.num_products = num_products
        np.random.seed(random_state)
        random.seed(random_state)
    
    def generate(self) -> pd.DataFrame:
        products = []
        
        for i in range(self.num_products):
            category = random.choice(list(self.CATEGORIES.keys()))
            subcategory = random.choice(self.CATEGORIES[category])
            brand = random.choice(self.BRANDS[category])
            
            adjective = random.choice(self.PRODUCT_ADJECTIVES)
            product_name = f"{adjective} {subcategory}"
            if random.random() > 0.5:
                product_name += f" by {brand}"
            
            description = self._generate_description(category, subcategory, brand)
            base_price = np.random.lognormal(mean=3.5, sigma=1.0)
            price = round(base_price, 2)
            rating = round(np.random.beta(8, 2) * 5, 1)
            num_reviews = int(np.random.exponential(scale=50))
            
            products.append({
                'product_id': f'P{i+1:06d}',
                'name': product_name,
                'description': description,
                'category': category,
                'subcategory': subcategory,
                'brand': brand,
                'price': price,
                'rating': rating,
                'num_reviews': num_reviews,
                'created_date': self._random_date()
            })
        
        return pd.DataFrame(products)
    
    def _generate_description(self, category: str, subcategory: str, brand: str) -> str:
        templates = [
            f"High-quality {subcategory} from {brand}. Perfect for everyday use.",
            f"Discover the latest {subcategory} technology. Brought to you by {brand}.",
            f"{brand}'s premium {subcategory} - combining style and functionality.",
            f"Experience excellence with this {subcategory}. A {brand} exclusive.",
            f"Top-rated {subcategory} designed for performance. By {brand}."
        ]
        return random.choice(templates)
    
    def _random_date(self) -> str:
        days_ago = random.randint(0, 730)
        date = datetime.now() - timedelta(days=days_ago)
        return date.strftime('%Y-%m-%d')


class UserDataGenerator:
    
    def __init__(self, num_users: int = 5000, random_state: int = 42):
        self.num_users = num_users
        np.random.seed(random_state)
        random.seed(random_state)
    
    def generate(self) -> pd.DataFrame:
        users = []
        
        for i in range(self.num_users):
            age = int(np.random.normal(35, 15))
            age = max(18, min(80, age))
            
            gender = random.choice(['M', 'F', 'Other'])
            location = random.choice(['Urban', 'Suburban', 'Rural'])
            days_since_signup = random.randint(30, 1095)
            signup_date = datetime.now() - timedelta(days=days_since_signup)
            
            users.append({
                'user_id': f'U{i+1:06d}',
                'age': age,
                'gender': gender,
                'location': location,
                'signup_date': signup_date.strftime('%Y-%m-%d'),
                'days_since_signup': days_since_signup
            })
        
        return pd.DataFrame(users)


class InteractionDataGenerator:
    
    EVENT_TYPES = ['view', 'add_to_cart', 'purchase']
    EVENT_WEIGHTS = [0.7, 0.2, 0.1]
    
    def __init__(self, num_interactions: int = 50000, random_state: int = 42):
        self.num_interactions = num_interactions
        np.random.seed(random_state)
        random.seed(random_state)
    
    def generate(self, users_df: pd.DataFrame, products_df: pd.DataFrame) -> pd.DataFrame:
        interactions = []
        user_ids = users_df['user_id'].tolist()
        product_ids = products_df['product_id'].tolist()
        
        user_preferences = {}
        categories = products_df['category'].unique()
        
        for user_id in user_ids:
            num_prefs = random.randint(1, 3)
            user_preferences[user_id] = random.sample(list(categories), num_prefs)
        
        for i in range(self.num_interactions):
            user_id = random.choice(user_ids)
            
            if random.random() < 0.7 and user_id in user_preferences:
                preferred_cats = user_preferences[user_id]
                preferred_products = products_df[
                    products_df['category'].isin(preferred_cats)
                ]['product_id'].tolist()
                product_id = random.choice(preferred_products) if preferred_products else random.choice(product_ids)
            else:
                product_id = random.choice(product_ids)
            
            event_type = random.choices(self.EVENT_TYPES, weights=self.EVENT_WEIGHTS)[0]
            days_ago = random.randint(0, 180)
            hours_ago = random.randint(0, 24)
            timestamp = datetime.now() - timedelta(days=days_ago, hours=hours_ago)
            search_query = self._generate_query(products_df, product_id) if random.random() < 0.5 else None
            
            interactions.append({
                'interaction_id': f'I{i+1:08d}',
                'user_id': user_id,
                'product_id': product_id,
                'event_type': event_type,
                'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'search_query': search_query
            })
        
        return pd.DataFrame(interactions)
    
    def _generate_query(self, products_df: pd.DataFrame, product_id: str) -> str:
        product = products_df[products_df['product_id'] == product_id].iloc[0]
        query_templates = [
            product['subcategory'].lower(),
            product['category'].lower(),
            f"{product['subcategory']} {product['brand']}".lower(),
            f"best {product['subcategory']}".lower(),
            f"cheap {product['category']}".lower(),
            product['name'].lower()
        ]
        return random.choice(query_templates)


class QueryDataGenerator:
    
    QUERY_TEMPLATES = [
        "best {} for {}",
        "cheap {}",
        "{} under {}",
        "{} for {}",
        "top rated {}",
        "affordable {}",
        "{} with {}",
        "buy {} online",
        "{} near me",
        "discount on {}"
    ]
    
    QUERY_CONTEXTS = ['home', 'work', 'gym', 'outdoor', 'party', 'casual', 'formal']
    PRICE_POINTS = ['$20', '$50', '$100', '$200']
    
    def __init__(self, num_queries: int = 1000, random_state: int = 42):
        self.num_queries = num_queries
        np.random.seed(random_state)
        random.seed(random_state)
    
    def generate(self, products_df: pd.DataFrame) -> pd.DataFrame:
        queries = []
        subcategories = products_df['subcategory'].unique()
        categories = products_df['category'].unique()
        
        for i in range(self.num_queries):
            if random.random() < 0.5:
                base_term = random.choice(subcategories).lower()
            else:
                base_term = random.choice(categories).lower()
            
            template = random.choice(self.QUERY_TEMPLATES)
            
            if '{}' in template:
                if template.count('{}') == 1:
                    query = template.format(base_term)
                else:
                    context = random.choice(self.QUERY_CONTEXTS + self.PRICE_POINTS)
                    query = template.format(base_term, context)
            else:
                query = base_term
            
            if random.random() < 0.1:
                query = self._add_typo(query)
            
            popularity = int(np.random.exponential(scale=20))
            
            queries.append({
                'query_id': f'Q{i+1:06d}',
                'query_text': query,
                'popularity': popularity,
                'has_typo': '1' if self._has_typo(query) else '0'
            })
        
        return pd.DataFrame(queries)
    
    def _add_typo(self, text: str) -> str:
        if len(text) < 3:
            return text
        
        words = text.split()
        if not words:
            return text
        
        word_idx = random.randint(0, len(words) - 1)
        word = words[word_idx]
        
        if len(word) < 3:
            return text
        
        typo_type = random.choice(['swap', 'delete', 'duplicate'])
        
        if typo_type == 'swap' and len(word) > 2:
            idx = random.randint(0, len(word) - 2)
            word = word[:idx] + word[idx+1] + word[idx] + word[idx+2:]
        elif typo_type == 'delete':
            idx = random.randint(0, len(word) - 1)
            word = word[:idx] + word[idx+1:]
        elif typo_type == 'duplicate':
            idx = random.randint(0, len(word) - 1)
            word = word[:idx] + word[idx] + word[idx:]
        
        words[word_idx] = word
        return ' '.join(words)
    
    def _has_typo(self, text: str) -> bool:
        return random.random() < 0.1


def generate_all_data(config: dict, save: bool = True) -> Tuple[pd.DataFrame, ...]:
    random_state = config.get('random_state', 42)
    
    print("Generating products...")
    product_gen = ProductDataGenerator(
        num_products=config['data']['num_products'],
        random_state=random_state
    )
    products_df = product_gen.generate()
    
    print("Generating users...")
    user_gen = UserDataGenerator(
        num_users=config['data']['num_users'],
        random_state=random_state
    )
    users_df = user_gen.generate()
    
    print("Generating interactions...")
    interaction_gen = InteractionDataGenerator(
        num_interactions=config['data']['num_interactions'],
        random_state=random_state
    )
    interactions_df = interaction_gen.generate(users_df, products_df)
    
    print("Generating queries...")
    query_gen = QueryDataGenerator(
        num_queries=config['data']['num_queries'],
        random_state=random_state
    )
    queries_df = query_gen.generate(products_df)
    
    if save:
        from pathlib import Path
        raw_dir = Path(config['data']['raw_dir'])
        raw_dir.mkdir(parents=True, exist_ok=True)
        
        products_df.to_csv(raw_dir / config['data']['products_file'], index=False)
        users_df.to_csv(raw_dir / config['data']['users_file'], index=False)
        interactions_df.to_csv(raw_dir / config['data']['interactions_file'], index=False)
        queries_df.to_csv(raw_dir / config['data']['queries_file'], index=False)
        
        print(f"Data saved - Products: {len(products_df)}, Users: {len(users_df)}, Interactions: {len(interactions_df)}")
    
    return products_df, users_df, interactions_df, queries_df
