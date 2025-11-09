"""
Quick test to verify recommendation fallback logic works
"""
import pandas as pd
from pathlib import Path

# Load data
products_df = pd.read_csv('data/processed/products_processed.csv')
interactions_df = pd.read_csv('data/raw/interactions.csv')

user_id = 'U000001'
top_k = 5

print(f"Testing recommendations for user: {user_id}")
print("="*60)

# Get user's past interactions
user_interactions = interactions_df[interactions_df['user_id'] == user_id]
print(f"\nUser has {len(user_interactions)} interactions")

if len(user_interactions) > 0:
    # Get products user has interacted with
    interacted_products = user_interactions['product_id'].tolist()
    print(f"Interacted products: {interacted_products[:3]}...")
    
    # Find similar products using category
    similar_products = {}
    for product_id in interacted_products[:5]:
        product_info = products_df[products_df['product_id'] == product_id]
        if len(product_info) > 0:
            category = product_info.iloc[0]['category']
            print(f"\n  Product {product_id} is in category: {category}")
            
            # Find similar items in same category
            similar = products_df[
                (products_df['category'] == category) & 
                (~products_df['product_id'].isin(interacted_products))
            ].head(5)
            
            print(f"  Found {len(similar)} similar products")
            
            for _, row in similar.iterrows():
                if row['product_id'] not in similar_products:
                    similar_products[row['product_id']] = row
                    if len(similar_products) >= top_k:
                        break
        
        if len(similar_products) >= top_k:
            break
    
    print(f"\n{'='*60}")
    print(f"RECOMMENDATIONS ({len(similar_products)} found):")
    print("="*60)
    
    for i, (pid, row) in enumerate(list(similar_products.items())[:top_k], 1):
        print(f"\n{i}. {row['name']}")
        print(f"   ID: {pid} | Category: {row['category']}")
        print(f"   Price: ${row['price']:.2f} | Rating: {row.get('rating', 0):.1f}")
        print(f"   {row.get('description', '')[:80]}...")
else:
    print("\nNo interactions found - would use popular products")
    popular = products_df.nlargest(top_k, 'rating')
    print(f"\nTop {top_k} popular products:")
    for i, row in enumerate(popular.itertuples(), 1):
        print(f"{i}. {row.name} - ${row.price:.2f} (⭐ {row.rating:.1f})")
