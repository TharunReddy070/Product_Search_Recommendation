import pandas as pd
from typing import Dict, List, Tuple, Optional
import re


class SchemaValidator:
    
    def __init__(self):
        self.schema_mappings = {
            'products': {
                'product_id': ['product_id', 'id', 'productid', 'prod_id', 'sku', 'item_id'],
                'name': ['name', 'product_name', 'title', 'product_title', 'item_name'],
                'category': ['category', 'cat', 'type', 'product_type', 'category_name'],
                'brand': ['brand', 'manufacturer', 'make', 'vendor', 'supplier'],
                'price': ['price', 'cost', 'amount', 'price_usd', 'retail_price', 'unit_price'],
                'description': ['description', 'desc', 'details', 'product_description', 'summary']
            },
            'users': {
                'user_id': ['user_id', 'id', 'userid', 'customer_id', 'cust_id'],
                'age': ['age', 'user_age', 'customer_age'],
                'gender': ['gender', 'sex'],
                'location': ['location', 'city', 'region', 'address', 'country'],
                'signup_date': ['signup_date', 'registration_date', 'created_at', 'join_date', 'reg_date']
            },
            'interactions': {
                'user_id': ['user_id', 'userid', 'customer_id', 'cust_id'],
                'product_id': ['product_id', 'productid', 'prod_id', 'item_id', 'sku'],
                'interaction_type': ['interaction_type', 'event_type', 'action', 'type', 'event'],
                'timestamp': ['timestamp', 'time', 'datetime', 'date', 'created_at', 'event_time']
            },
            'queries': {
                'query_id': ['query_id', 'id', 'search_id'],
                'user_id': ['user_id', 'userid', 'customer_id'],
                'query_text': ['query_text', 'query', 'search_query', 'search_term', 'text'],
                'timestamp': ['timestamp', 'time', 'datetime', 'date', 'created_at']
            }
        }
        
        self.data_type_validators = {
            'product_id': 'string',
            'user_id': 'string',
            'query_id': 'string',
            'name': 'string',
            'category': 'string',
            'brand': 'string',
            'description': 'string',
            'price': 'numeric',
            'age': 'numeric',
            'gender': 'string',
            'location': 'string',
            'signup_date': 'datetime',
            'interaction_type': 'string',
            'timestamp': 'datetime',
            'query_text': 'string'
        }
    
    def normalize_column_name(self, col: str) -> str:
        col = col.lower().strip()
        col = re.sub(r'[^a-z0-9_]', '_', col)
        col = re.sub(r'_+', '_', col)
        return col.strip('_')
    
    def detect_column_mapping(self, df: pd.DataFrame, data_type: str) -> Tuple[Dict[str, str], List[str]]:
        if data_type.lower() not in self.schema_mappings:
            raise ValueError(f"Unknown data type: {data_type}")
        
        required_schema = self.schema_mappings[data_type.lower()]
        df_columns = [self.normalize_column_name(col) for col in df.columns]
        
        mapping = {}
        missing_fields = []
        
        for required_field, possible_names in required_schema.items():
            normalized_possible = [self.normalize_column_name(name) for name in possible_names]
            
            found = False
            for idx, df_col in enumerate(df_columns):
                if df_col in normalized_possible:
                    mapping[required_field] = df.columns[idx]
                    found = True
                    break
            
            if not found:
                missing_fields.append(required_field)
        
        return mapping, missing_fields
    
    def validate_data_types(self, df: pd.DataFrame, mapping: Dict[str, str]) -> List[str]:
        errors = []
        
        for required_field, df_column in mapping.items():
            expected_type = self.data_type_validators.get(required_field)
            
            if expected_type == 'numeric':
                if not pd.api.types.is_numeric_dtype(df[df_column]):
                    try:
                        pd.to_numeric(df[df_column], errors='coerce')
                    except:
                        errors.append(f"Column '{df_column}' (mapped to '{required_field}') should be numeric")
            
            elif expected_type == 'datetime':
                try:
                    pd.to_datetime(df[df_column], errors='coerce')
                except:
                    errors.append(f"Column '{df_column}' (mapped to '{required_field}') should be datetime")
        
        return errors
    
    def detect_headerless_data(self, df: pd.DataFrame, data_type: str) -> Tuple[bool, Optional[pd.DataFrame]]:
        """Detect if CSV has no headers and auto-assign column names."""
        if not all(isinstance(col, (int, float)) for col in df.columns):
            return False, None
        
        schema_cols = list(self.schema_mappings[data_type.lower()].keys())
        
        if len(df.columns) != len(schema_cols):
            return False, None
        
        df_with_headers = df.copy()
        df_with_headers.columns = schema_cols
        
        return True, df_with_headers
    
    def validate_and_transform(self, df: pd.DataFrame, data_type: str) -> Tuple[pd.DataFrame, Dict]:
        is_headerless, df_with_headers = self.detect_headerless_data(df, data_type)
        
        if is_headerless:
            df = df_with_headers
            validation_result = {
                'success': True,
                'mapping': {col: col for col in df.columns},
                'missing_fields': [],
                'data_type_errors': [],
                'warnings': ['Headerless data detected - auto-assigned column names based on position'],
                'is_headerless': True
            }
        else:
            validation_result = {'is_headerless': False}
        
        mapping, missing_fields = self.detect_column_mapping(df, data_type)
        
        if not is_headerless:
            validation_result = {
                'success': len(missing_fields) == 0,
                'mapping': mapping,
                'missing_fields': missing_fields,
                'data_type_errors': [],
                'warnings': [],
                'is_headerless': False
            }
        else:
            if missing_fields:
                validation_result['success'] = False
                validation_result['missing_fields'] = missing_fields
        
        if missing_fields:
            validation_result['success'] = False
            return df, validation_result
        
        type_errors = self.validate_data_types(df, mapping)
        validation_result['data_type_errors'] = type_errors
        
        df_transformed = df.copy()
        rename_dict = {v: k for k, v in mapping.items()}
        df_transformed = df_transformed.rename(columns=rename_dict)
        
        for required_field, df_column in mapping.items():
            if required_field in ['price', 'age']:
                try:
                    df_transformed[required_field] = pd.to_numeric(
                        df_transformed[required_field], 
                        errors='coerce'
                    )
                    null_count = df_transformed[required_field].isna().sum()
                    if null_count > 0:
                        validation_result['warnings'].append(
                            f"{null_count} rows have invalid {required_field} values (converted to NaN)"
                        )
                except Exception as e:
                    validation_result['data_type_errors'].append(str(e))
            
            elif required_field in ['signup_date', 'timestamp']:
                try:
                    df_transformed[required_field] = pd.to_datetime(
                        df_transformed[required_field], 
                        errors='coerce'
                    )
                    null_count = df_transformed[required_field].isna().sum()
                    if null_count > 0:
                        validation_result['warnings'].append(
                            f"{null_count} rows have invalid {required_field} values"
                        )
                except Exception as e:
                    validation_result['data_type_errors'].append(str(e))
        
        required_cols = list(self.schema_mappings[data_type.lower()].keys())
        df_transformed = df_transformed[required_cols]
        
        if type_errors:
            validation_result['success'] = False
        
        return df_transformed, validation_result
    
    def get_schema_template(self, data_type: str) -> pd.DataFrame:
        if data_type.lower() not in self.schema_mappings:
            raise ValueError(f"Unknown data type: {data_type}")
        
        columns = list(self.schema_mappings[data_type.lower()].keys())
        
        if data_type.lower() == 'products':
            data = {
                'product_id': ['P001', 'P002'],
                'name': ['Product 1', 'Product 2'],
                'category': ['Electronics', 'Clothing'],
                'brand': ['Brand A', 'Brand B'],
                'price': [99.99, 49.99],
                'description': ['Description 1', 'Description 2']
            }
        elif data_type.lower() == 'users':
            data = {
                'user_id': ['U001', 'U002'],
                'age': [25, 30],
                'gender': ['M', 'F'],
                'location': ['New York', 'Los Angeles'],
                'signup_date': ['2024-01-01', '2024-01-02']
            }
        elif data_type.lower() == 'interactions':
            data = {
                'user_id': ['U001', 'U002'],
                'product_id': ['P001', 'P002'],
                'interaction_type': ['view', 'purchase'],
                'timestamp': ['2024-01-01 10:00:00', '2024-01-02 11:00:00']
            }
        else:
            data = {
                'query_id': ['Q001', 'Q002'],
                'user_id': ['U001', 'U002'],
                'query_text': ['laptop', 'shoes'],
                'timestamp': ['2024-01-01 10:00:00', '2024-01-02 11:00:00']
            }
        
        return pd.DataFrame(data)


if __name__ == "__main__":
    validator = SchemaValidator()
    
    print("Testing Schema Validator\n")
    print("="*60)
    
    test_df = pd.DataFrame({
        'id': ['P001', 'P002', 'P003'],
        'product_name': ['Laptop', 'Shirt', 'Phone'],
        'type': ['Electronics', 'Clothing', 'Electronics'],
        'manufacturer': ['Dell', 'Nike', 'Apple'],
        'cost': [999.99, 49.99, 799.99],
        'details': ['Gaming laptop', 'Cotton shirt', 'Smartphone']
    })
    
    print("Original DataFrame:")
    print(test_df.head())
    print()
    
    transformed_df, result = validator.validate_and_transform(test_df, 'products')
    
    print("Validation Result:")
    print(f"Success: {result['success']}")
    print(f"Mapping: {result['mapping']}")
    print(f"Missing Fields: {result['missing_fields']}")
    print(f"Data Type Errors: {result['data_type_errors']}")
    print(f"Warnings: {result['warnings']}")
    print()
    
    if result['success']:
        print("Transformed DataFrame:")
        print(transformed_df.head())
    
    print("\n" + "="*60)
    print("\nSchema Template for Products:")
    print(validator.get_schema_template('products'))
