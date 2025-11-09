import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import re
from datetime import datetime
import warnings


class AdvancedSchemaHandler:
    """
    Handles 3 real-time data scenarios:
    1. Unstructured description -> Structured columns (NLP extraction)
    2. Extra columns (dynamic schema extension)
    3. Missing columns (smart defaults)
    """
    
    def __init__(self, mode: str = 'dynamic'):
        """
        Args:
            mode: 'dynamic' (keep extra columns) or 'strict' (discard extra columns)
        """
        self.mode = mode
        
        self.standard_schema = {
            'products': ['product_id', 'name', 'category', 'brand', 'price', 'description'],
            'users': ['user_id', 'age', 'gender', 'location', 'signup_date'],
            'interactions': ['user_id', 'product_id', 'interaction_type', 'timestamp'],
            'queries': ['query_id', 'user_id', 'query_text', 'timestamp']
        }
        
        self.smart_defaults = {
            'category': 'Uncategorized',
            'brand': 'Generic',
            'description': '',
            'price': 0.0,
            'age': 25,
            'gender': 'Unknown',
            'location': 'Unknown',
            'interaction_type': 'view',
            'query_text': ''
        }
        
        self.column_variations = {
            'product_id': ['product_id', 'id', 'productid', 'prod_id', 'sku', 'item_id'],
            'name': ['name', 'product_name', 'title', 'product_title', 'item_name'],
            'category': ['category', 'cat', 'type', 'product_type', 'category_name'],
            'brand': ['brand', 'manufacturer', 'make', 'vendor', 'supplier'],
            'price': ['price', 'cost', 'amount', 'price_usd', 'retail_price', 'unit_price'],
            'description': ['description', 'desc', 'details', 'product_description', 'summary'],
            'user_id': ['user_id', 'id', 'userid', 'customer_id', 'cust_id'],
            'age': ['age', 'user_age', 'customer_age'],
            'gender': ['gender', 'sex'],
            'location': ['location', 'city', 'region', 'address', 'country'],
            'signup_date': ['signup_date', 'registration_date', 'created_at', 'join_date'],
            'interaction_type': ['interaction_type', 'event_type', 'action', 'type', 'event'],
            'timestamp': ['timestamp', 'time', 'datetime', 'date', 'created_at', 'event_time'],
            'query_id': ['query_id', 'id', 'search_id'],
            'query_text': ['query_text', 'query', 'search_query', 'search_term', 'text']
        }
        
        self.nlp_extraction_patterns = {
            'storage': r'(\d+\s*(?:GB|TB|MB))\s*(?:storage|SSD|HDD)?',
            'color': r'\b(black|white|blue|red|green|silver|gold|purple|pink|gray|grey|rose|bronze)\b',
            'screen_size': r'(\d+\.?\d*)\s*(?:inch|"|\'\')\s*(?:screen|display)?',
            'ram': r'(\d+)\s*GB\s*(?:RAM|memory)',
            'processor': r'(i\d[-\s]?\w+|Ryzen\s*\d+|M\d+|Snapdragon\s*\d+|A\d+\s*Bionic|Pentium|Celeron)',
            'warranty': r'(\d+)\s*(?:year|yr|month|mo)\s*warranty',
            'battery': r'(\d+)\s*(?:hour|hr|mAh)\s*(?:battery|life)?',
            'refresh_rate': r'(\d+)\s*Hz',
            'resolution': r'(4K|HD|Full HD|2K|8K|1080p|720p|4320p)',
            'display_type': r'\b(OLED|LCD|LED|AMOLED|IPS|Retina|TFT)\b',
            'connectivity': r'\b(WiFi|Bluetooth|5G|4G|LTE|NFC|GPS)\b',
            'camera': r'(\d+)\s*MP',
            'weight': r'(\d+\.?\d*)\s*(?:kg|lb|g|grams?|pounds?)',
            'case_size': r'(\d+)\s*mm\s*(?:case)?',
            'waterproof': r'\b(waterproof|water\s*resistant|IP\d+)\b'
        }
    
    def normalize_column(self, col: str) -> str:
        """Normalize column name."""
        col = col.lower().strip()
        col = re.sub(r'[^a-z0-9_]', '_', col)
        col = re.sub(r'_+', '_', col)
        return col.strip('_')
    
    def extract_features_from_description(self, description: str) -> Dict[str, Any]:
        """
        SCENARIO 1: Extract structured data from unstructured description using NLP.
        
        Handles messy real-world descriptions:
        - Features in random order
        - Conversational text (not comma-separated)
        - Multiple products/features in one sentence
        
        Example:
            Input: "Looking for a purple color phone with 256GB storage? This 6.7inch screen device runs on A16 Bionic"
            Output: {
                'storage': '256GB',
                'color': 'purple',
                'screen_size': '6.7',
                'processor': 'A16 Bionic'
            }
        """
        if pd.isna(description) or not description:
            return {}
        
        extracted = {}
        description_lower = description.lower()
        
        for feature, pattern in self.nlp_extraction_patterns.items():
            matches = re.findall(pattern, description_lower, re.IGNORECASE)
            if matches:
                if feature in ['color', 'connectivity', 'waterproof']:
                    extracted[feature] = ', '.join(matches) if len(matches) > 1 else matches[0]
                else:
                    extracted[feature] = matches[0]
        
        return extracted
    
    def map_columns(self, df: pd.DataFrame, data_type: str) -> Tuple[Dict[str, str], List[str], List[str]]:
        """
        Map uploaded columns to standard schema.
        
        Returns:
            - mapping: {standard_col: uploaded_col}
            - missing_cols: standard columns not found
            - extra_cols: uploaded columns not in standard schema
        """
        df_columns = [self.normalize_column(col) for col in df.columns]
        standard_cols = self.standard_schema[data_type]
        
        mapping = {}
        missing_cols = []
        extra_cols = list(df.columns)
        
        for std_col in standard_cols:
            variations = [self.normalize_column(v) for v in self.column_variations.get(std_col, [std_col])]
            
            found = False
            for idx, df_col in enumerate(df_columns):
                if df_col in variations:
                    mapping[std_col] = df.columns[idx]
                    extra_cols.remove(df.columns[idx])
                    found = True
                    break
            
            if not found:
                missing_cols.append(std_col)
        
        return mapping, missing_cols, extra_cols
    
    def handle_missing_columns(self, df: pd.DataFrame, missing_cols: List[str], 
                               mapping: Dict[str, str]) -> pd.DataFrame:
        """
        SCENARIO 3: Handle missing columns with smart defaults.
        
        Priority:
        1. Auto-generate IDs if missing (critical!)
        2. Auto-generate from existing data (e.g., description from name)
        3. Use median/mode for numeric/categorical
        4. Use predefined defaults
        5. Use NULL as last resort
        """
        df = df.copy()
        
        for col in missing_cols:
            if col in ['product_id', 'user_id', 'query_id']:
                prefix = col.split('_')[0][0].upper()
                start_id = 9000
                df[col] = [f"{prefix}{start_id + i:04d}" for i in range(len(df))]
            
            elif col == 'description' and 'name' in df.columns:
                df[col] = df['name'].apply(
                    lambda x: f"Product: {x}" if pd.notna(x) else ""
                )
            
            elif col == 'category' and 'name' in df.columns:
                df[col] = df['name'].apply(self._guess_category)
            
            elif col == 'price':
                if 'price' in df.columns:
                    median_price = df['price'].median()
                    df[col] = median_price if not pd.isna(median_price) else 0.0
                else:
                    df[col] = self.smart_defaults.get(col, 0.0)
            
            elif col == 'timestamp' or col == 'signup_date':
                df[col] = pd.Timestamp.now()
            
            elif col in self.smart_defaults:
                df[col] = self.smart_defaults[col]
            
            else:
                df[col] = None
        
        return df
    
    def handle_extra_columns(self, df: pd.DataFrame, extra_cols: List[str], 
                            data_type: str) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
        """
        SCENARIO 2: Handle extra columns based on mode.
        
        mode='dynamic': Keep all columns (standard + extra)
        mode='strict': Keep only standard columns
        
        Returns:
            - df: processed DataFrame
            - column_info: {
                'standard': list of standard columns,
                'extra': list of extra columns kept,
                'ui_display': list of columns to show in UI
              }
        """
        standard_cols = self.standard_schema[data_type]
        
        column_info = {
            'standard': standard_cols,
            'extra': [],
            'ui_display': standard_cols
        }
        
        if self.mode == 'dynamic':
            column_info['extra'] = extra_cols
            column_info['all_columns'] = standard_cols + extra_cols
        else:
            df = df[standard_cols]
        
        return df, column_info
    
    def process_nlp_extraction(self, df: pd.DataFrame, data_type: str) -> pd.DataFrame:
        """
        SCENARIO 1: Extract features from description column.
        """
        if data_type != 'products' or 'description' not in df.columns:
            return df
        
        df = df.copy()
        
        extracted_features = df['description'].apply(self.extract_features_from_description)
        
        for idx, features in extracted_features.items():
            for feature, value in features.items():
                if feature not in df.columns:
                    df.loc[idx, feature] = value
        
        return df
    
    def _guess_category(self, product_name: str) -> str:
        """Simple category guesser based on keywords."""
        if pd.isna(product_name):
            return 'Uncategorized'
        
        name_lower = product_name.lower()
        
        category_keywords = {
            'Electronics': ['phone', 'laptop', 'tablet', 'computer', 'tv', 'camera', 'headphone'],
            'Clothing': ['shirt', 'pant', 'dress', 'jacket', 'shoe', 'jean', 'sweater'],
            'Home': ['furniture', 'bed', 'chair', 'table', 'lamp', 'sofa'],
            'Books': ['book', 'novel', 'guide', 'manual'],
            'Sports': ['ball', 'bat', 'racket', 'gym', 'fitness', 'yoga']
        }
        
        for category, keywords in category_keywords.items():
            if any(keyword in name_lower for keyword in keywords):
                return category
        
        return 'Uncategorized'
    
    def validate_and_transform(self, df: pd.DataFrame, data_type: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Complete pipeline handling all 3 scenarios.
        
        Returns:
            - transformed_df: processed DataFrame
            - result: validation info
        """
        result = {
            'success': True,
            'warnings': [],
            'errors': [],
            'scenario_1_nlp_extracted': [],
            'scenario_2_extra_columns': [],
            'scenario_3_missing_columns': [],
            'mapping': {}
        }
        
        mapping, missing_cols, extra_cols = self.map_columns(df, data_type)
        result['mapping'] = mapping
        
        df_transformed = df.rename(columns={v: k for k, v in mapping.items()})
        
        if missing_cols:
            result['scenario_3_missing_columns'] = missing_cols
            result['warnings'].append(f"Missing columns filled with smart defaults: {missing_cols}")
            df_transformed = self.handle_missing_columns(df_transformed, missing_cols, mapping)
        
        if extra_cols:
            result['scenario_2_extra_columns'] = extra_cols
            if self.mode == 'dynamic':
                result['warnings'].append(f"Extra columns kept for model improvement: {extra_cols}")
                for col in extra_cols:
                    if col not in df_transformed.columns:
                        df_transformed[col] = df[col]
            else:
                result['warnings'].append(f"Extra columns ignored (strict mode): {extra_cols}")
        
        df_transformed = self.process_nlp_extraction(df_transformed, data_type)
        
        nlp_cols = [col for col in df_transformed.columns 
                    if col in self.nlp_extraction_patterns.keys()]
        if nlp_cols:
            result['scenario_1_nlp_extracted'] = nlp_cols
            result['warnings'].append(f"NLP extracted features: {nlp_cols}")
        
        df_final, column_info = self.handle_extra_columns(df_transformed, extra_cols, data_type)
        result['column_info'] = column_info
        
        return df_final, result


if __name__ == "__main__":
    print("="*80)
    print("TESTING ADVANCED SCHEMA HANDLER - ALL 3 SCENARIOS")
    print("="*80)
    
    print("\n" + "="*80)
    print("SCENARIO 1: Unstructured Description -> Structured Columns")
    print("="*80)
    
    df_scenario1 = pd.DataFrame({
        'product_id': ['P001', 'P002', 'P003'],
        'name': ['Smartphone', 'Laptop', 'Headphones'],
        'category': ['Electronics', 'Electronics', 'Electronics'],
        'brand': ['Apple', 'Dell', 'Sony'],
        'price': [999, 1299, 199],
        'description': [
            'iPhone 14 Pro 256GB Purple 6.7inch A16 Bionic 1 year warranty',
            'Gaming Laptop 16GB RAM i7 processor 512GB SSD 15.6inch',
            'Wireless Headphones black 20 hour battery'
        ]
    })
    
    handler = AdvancedSchemaHandler(mode='dynamic')
    df_result1, result1 = handler.validate_and_transform(df_scenario1, 'products')
    
    print("\nOriginal Data:")
    print(df_scenario1[['name', 'description']].to_string(index=False))
    print("\nExtracted Features:")
    print(f"NLP Extracted: {result1['scenario_1_nlp_extracted']}")
    print("\nTransformed Data (showing new columns):")
    if result1['scenario_1_nlp_extracted']:
        print(df_result1[['name'] + result1['scenario_1_nlp_extracted']].to_string(index=False))
    
    print("\n" + "="*80)
    print("SCENARIO 2: Extra Columns in Uploaded Data")
    print("="*80)
    
    df_scenario2 = pd.DataFrame({
        'id': ['P001', 'P002'],
        'product_name': ['Laptop', 'Phone'],
        'cost': [999, 699],
        'warranty_years': [2, 1],
        'eco_rating': ['A+', 'A'],
        'manufacturer_country': ['USA', 'China']
    })
    
    print("\nOriginal Columns:")
    print(list(df_scenario2.columns))
    
    df_result2, result2 = handler.validate_and_transform(df_scenario2, 'products')
    
    print(f"\nStandard Columns: {result2['column_info']['standard']}")
    print(f"Extra Columns: {result2['scenario_2_extra_columns']}")
    print(f"UI Display Columns: {result2['column_info']['ui_display']}")
    print(f"\nMode: {handler.mode}")
    print(f"All Columns in Result: {list(df_result2.columns)}")
    
    print("\n" + "="*80)
    print("SCENARIO 3: Missing Columns with Smart Defaults")
    print("="*80)
    
    df_scenario3 = pd.DataFrame({
        'product_id': ['P001', 'P002', 'P003'],
        'name': ['Gaming Laptop', 'Running Shoes', 'Coffee Maker'],
        'price': [1299, 89, 149]
    })
    
    print("\nOriginal Columns:")
    print(list(df_scenario3.columns))
    
    df_result3, result3 = handler.validate_and_transform(df_scenario3, 'products')
    
    print(f"\nMissing Columns: {result3['scenario_3_missing_columns']}")
    print("\nSmart Defaults Applied:")
    print(df_result3[['name', 'category', 'brand', 'description']].to_string(index=False))
    
    print("\n" + "="*80)
    print("COMPARISON: DYNAMIC vs STRICT MODE")
    print("="*80)
    
    test_df = pd.DataFrame({
        'id': ['P001'],
        'name': ['Laptop'],
        'price': [999],
        'warranty_years': [2],
        'supplier_id': ['SUP001']
    })
    
    handler_dynamic = AdvancedSchemaHandler(mode='dynamic')
    handler_strict = AdvancedSchemaHandler(mode='strict')
    
    df_dynamic, result_dynamic = handler_dynamic.validate_and_transform(test_df, 'products')
    df_strict, result_strict = handler_strict.validate_and_transform(test_df, 'products')
    
    print("\nDynamic Mode - All Columns:")
    print(list(df_dynamic.columns))
    print(f"Extra columns kept: {result_dynamic['scenario_2_extra_columns']}")
    
    print("\nStrict Mode - Standard Only:")
    print(list(df_strict.columns))
    print(f"Extra columns ignored: {result_strict['scenario_2_extra_columns']}")
    
    print("\n" + "="*80)
    print("RECOMMENDATION: Use 'dynamic' mode for better ML models")
    print("="*80)
