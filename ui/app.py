import streamlit as st
import pandas as pd
import numpy as np
import requests
from pathlib import Path
import sys
import time
from datetime import datetime
import shutil
import subprocess

st.set_page_config(
    page_title="ML Product Search & Data Management",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.append(str(Path(__file__).parent.parent))

from src.utils.advanced_schema_handler import AdvancedSchemaHandler

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .product-card {
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #f9f9f9;
    }
    .upload-section {
        border: 2px dashed #1f77b4;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #f0f8ff;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

API_URL = "http://localhost:8000"
RAW_DIR = Path("data/raw")
BACKUP_DIR = Path("data/backups")

st.markdown('<div class="main-header">🔍 ML-Powered Product Search & Data Management</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📤 Data Upload & Management", "🔍 Product Search", "⭐ Recommendations", "📊 System Status"])


with tab1:
    st.header("Data Upload & Management")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="upload-section">
            <h3>📁 Upload New Data</h3>
            <p>Upload CSV or Excel files to update the product catalog, user database, or interaction logs.</p>
            <p>The system will automatically retrain all models after upload.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.subheader("Upload File")
        
        data_type = st.selectbox(
            "Select Data Type",
            ["Products", "Users", "Interactions", "Queries"],
            help="Choose what type of data you're uploading"
        )
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'xls'],
            help="Upload CSV or Excel file"
        )
        
        if uploaded_file is not None:
            st.success(f"File '{uploaded_file.name}' uploaded successfully!")
            
            try:
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.write(f"**Original Data Preview:** {len(df)} rows, {len(df.columns)} columns")
                st.dataframe(df.head(10), use_container_width=True)
                
                st.subheader("🔍 Schema Validation & Auto-Mapping")
                
                handler = AdvancedSchemaHandler(mode='dynamic')
                df_transformed, validation_result = handler.validate_and_transform(df, data_type.lower())
                
                if validation_result.get('is_headerless'):
                    st.success("✅ **Headerless Data Detected!**")
                    st.info("📋 Auto-assigned column names based on position (left to right)")
                
                mapping = validation_result.get('mapping', {})
                if mapping:
                    st.info("📋 **Column Mapping Detected:**")
                    mapping_df = pd.DataFrame([
                        {"Your Column": orig, "Maps To": req}
                        for req, orig in mapping.items()
                    ])
                    st.table(mapping_df)
                
                missing_cols = validation_result.get('scenario_3_missing_columns', [])
                if missing_cols:
                    st.warning(f"⚠️ **Missing Columns (using smart defaults):** {', '.join(missing_cols)}")
                
                extra_cols = validation_result.get('scenario_2_extra_columns', [])
                if extra_cols:
                    st.info(f"📊 **Extra columns kept for model improvement:** {', '.join(extra_cols)}")
                
                nlp_cols = validation_result.get('scenario_1_nlp_extracted', [])
                if nlp_cols:
                    st.success(f"✨ **NLP extracted features:** {', '.join(nlp_cols)}")
                
                if validation_result.get('errors'):
                    st.error("❌ **Validation Errors:**")
                    for error in validation_result['errors']:
                        st.write(f"- {error}")
                
                else:
                    st.success("✅ **Schema Validation Passed!**")
                    
                    if validation_result.get('warnings'):
                        st.warning("⚠️ **Warnings:**")
                        for warning in validation_result['warnings']:
                            st.write(f"- {warning}")
                    
                    st.write("**Transformed Data Preview:**")
                    st.dataframe(df_transformed.head(10), use_container_width=True)
                    
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Total Rows", f"{len(df_transformed):,}")
                    with col_b:
                        st.metric("Valid Rows", f"{len(df_transformed.dropna()):,}")
                    with col_c:
                        st.metric("File Size", f"{uploaded_file.size / 1024:.1f} KB")
                    
                    st.subheader("Processing Options")
                    
                    upload_mode = st.radio(
                        "Upload Mode:",
                        options=["Replace existing data", "Append to existing data"],
                        index=0,
                        help="Replace: Overwrites the file | Append: Adds new rows to existing data"
                    )
                    
                    create_backup = st.checkbox("Create backup of existing data", value=True)
                    retrain_models = st.checkbox("Retrain models after upload", value=True)
                    
                    if st.button("🚀 Process & Deploy", type="primary", use_container_width=True):
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        status_text.text("📋 Step 1/5: Creating backup...")
                        progress_bar.progress(20)
                        
                        if create_backup:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            backup_path = BACKUP_DIR / timestamp
                            backup_path.mkdir(parents=True, exist_ok=True)
                            
                            filename = f"{data_type.lower()}.csv"
                            existing_file = RAW_DIR / filename
                            if existing_file.exists():
                                shutil.copy2(existing_file, backup_path / filename)
                                st.success(f"✅ Backup created: {backup_path}")
                        
                        status_text.text("💾 Step 2/5: Saving new data...")
                        progress_bar.progress(40)
                        time.sleep(0.5)
                        
                        filename = f"{data_type.lower()}.csv"
                        output_path = RAW_DIR / filename
                        
                        if upload_mode == "Append to existing data" and output_path.exists():
                            existing_df = pd.read_csv(output_path)
                            combined_df = pd.concat([existing_df, df_transformed], ignore_index=True)
                            combined_df.to_csv(output_path, index=False)
                            st.success(f"✅ Added {len(df_transformed)} new rows to {output_path} (Total: {len(combined_df)} rows)")
                        else:
                            df_transformed.to_csv(output_path, index=False)
                            st.success(f"✅ Transformed data saved to {output_path} ({len(df_transformed)} rows)")
                        
                        if retrain_models:
                            status_text.text("🔄 Step 3/5: Preprocessing data...")
                            progress_bar.progress(60)
                            time.sleep(1)
                            
                            status_text.text("🧠 Step 4/5: Retraining models...")
                            progress_bar.progress(80)
                            
                            try:
                                result = subprocess.run(
                                    [sys.executable, "scripts/auto_retrain.py", "--once"],
                                    capture_output=True,
                                    text=True,
                                    timeout=300
                                )
                                
                                if result.returncode == 0:
                                    st.success("✅ Models retrained successfully!")
                                else:
                                    st.warning(f"⚠️ Retrain completed with warnings")
                                    with st.expander("View logs"):
                                        st.code(result.stdout)
                                        if result.stderr:
                                            st.code(result.stderr)
                            
                            except subprocess.TimeoutExpired:
                                st.warning("⚠️ Retraining is taking longer than expected. It will continue in the background.")
                            except Exception as e:
                                st.error(f"❌ Error during retraining: {str(e)}")
                        
                        status_text.text("✅ Step 5/5: Complete!")
                        progress_bar.progress(100)
                        time.sleep(0.5)
                        
                        st.balloons()
                        st.success(f"""
                        ### 🎉 Upload Complete!
                        
                        - **Data Type:** {data_type}
                        - **Rows Uploaded:** {len(df_transformed):,}
                        - **Columns Mapped:** {len(mapping)}
                        - **File:** {filename}
                        - **Backup:** {'Created' if create_backup else 'Skipped'}
                        - **Models:** {'Retrained' if retrain_models else 'Not retrained'}
                        
                        You can now use the updated data in the Search tab!
                        """)
                        
                        if retrain_models:
                            st.info("💡 Tip: The API will automatically load the new models on the next request.")
                        
                        time.sleep(2)
                        st.rerun()
            
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
    
    with col2:
        st.subheader("📊 Current Data Status")
        
        data_files = {
            'Products': RAW_DIR / 'products.csv',
            'Users': RAW_DIR / 'users.csv',
            'Interactions': RAW_DIR / 'interactions.csv',
            'Queries': RAW_DIR / 'queries.csv'
        }
        
        for name, filepath in data_files.items():
            with st.container():
                if filepath.exists():
                    df = pd.read_csv(filepath)
                    last_modified = datetime.fromtimestamp(filepath.stat().st_mtime)
                    
                    st.markdown(f"**{name}**")
                    st.metric("Rows", f"{len(df):,}")
                    st.caption(f"Last updated: {last_modified.strftime('%Y-%m-%d %H:%M')}")
                else:
                    st.markdown(f"**{name}**")
                    st.error("No data file")
                
                st.markdown("---")
        
        st.subheader("📦 Backups")
        if BACKUP_DIR.exists():
            backups = sorted(BACKUP_DIR.iterdir(), reverse=True)
            st.metric("Total Backups", len(backups))
            
            if backups:
                latest = backups[0].name
                st.caption(f"Latest: {latest}")
        else:
            st.info("No backups yet")


with tab2:
    st.header("🔍 Product Search")
    
    with st.sidebar:
        st.header("Search Settings")
        
        st.subheader("User Profile")
        user_id = st.text_input("User ID", value="U000001")
        
        st.subheader("Results")
        top_k = st.slider("Number of results", 5, 50, 10)
        
        st.subheader("Filters")
        use_filters = st.checkbox("Apply filters")
        
        category_filter = None
        price_min = None
        price_max = None
        
        if use_filters:
            categories = ["All", "Electronics", "Clothing", "Home & Kitchen", "Sports", "Beauty", "Books", "Toys", "Groceries"]
            category = st.selectbox("Category", categories)
            if category != "All":
                category_filter = category
            
            price_range = st.slider("Price Range ($)", 0, 1000, (0, 1000))
            price_min = price_range[0]
            price_max = price_range[1]
    
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "What are you looking for?",
            placeholder="e.g., laptop, running shoes, party dress...",
            label_visibility="collapsed"
        )
    with col2:
        search_button = st.button("Search", type="primary", use_container_width=True)
    
    if (search_button or query) and query:
        with st.spinner("Searching..."):
            try:
                filters = {}
                if use_filters:
                    if category_filter:
                        filters['category'] = category_filter
                    if price_min is not None:
                        filters['price_min'] = price_min
                    if price_max is not None:
                        filters['price_max'] = price_max
                
                response = requests.post(
                    f"{API_URL}/search_recommendations",
                    json={
                        "user_id": user_id,
                        "query": query,
                        "top_k": top_k,
                        "filters": filters if filters else None
                    }
                )
                
                if response.status_code == 200:
                    data = response.json()
                    
                    st.success(f"Search completed in {data['query_time_ms']:.0f}ms")
                    
                    st.subheader(f"Search Results for: \"{query}\"")
                    
                    if data['search_results']:
                        for idx, product in enumerate(data['search_results'], 1):
                            with st.expander(
                                f"**{idx}. {product['name']}** - ${product['price']:.2f} (Rating: {product['rating']:.1f})",
                                expanded=(idx <= 3)
                            ):
                                col1, col2 = st.columns([3, 1])
                                
                                with col1:
                                    st.markdown(f"**Category:** {product['category']}")
                                    st.markdown(f"**Brand:** {product['brand']}")
                                    st.markdown(f"**Description:** {product['description']}")
                                
                                with col2:
                                    st.metric("Price", f"${product['price']:.2f}")
                                    st.metric("Rating", f"{product['rating']:.1f}/5.0")
                                    st.metric("Relevance", f"{product['score']:.3f}")
                    else:
                        st.warning("No results found. Try a different query.")
                
                else:
                    st.error(f"Error: {response.status_code}")
            
            except requests.exceptions.ConnectionError:
                st.error("⚠️ Cannot connect to API. Make sure the API server is running.")
                st.code("python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000")
            except Exception as e:
                st.error(f"Error: {str(e)}")


with tab3:
    st.header("⭐ Personalized Recommendations")
    
    user_id_rec = st.text_input("Enter User ID for recommendations", value="U000001", key="rec_user_id")
    num_recommendations = st.slider("Number of recommendations", 5, 20, 10, key="num_rec")
    
    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Generating recommendations..."):
            try:
                response = requests.post(
                    f"{API_URL}/recommend/{user_id_rec}?top_k={num_recommendations}"
                )
                
                if response.status_code == 200:
                    data = response.json()
                    
                    st.success(f"Generated {len(data['recommendations'])} recommendations")
                    
                    cols = st.columns(3)
                    for idx, product in enumerate(data['recommendations']):
                        with cols[idx % 3]:
                            st.markdown(f"""
                            <div class="product-card">
                                <h4>{product['name']}</h4>
                                <p><strong>{product['category']}</strong></p>
                                <p>{product['description'][:80]}...</p>
                                <p><strong>${product['price']:.2f}</strong> | ⭐ {product['rating']:.1f}</p>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.error("Failed to get recommendations")
            
            except Exception as e:
                st.error(f"Error: {str(e)}")


with tab4:
    st.header("📊 System Status")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🖥️ API Health")
        
        if st.button("Check API Status", use_container_width=True):
            try:
                response = requests.get(f"{API_URL}/health")
                if response.status_code == 200:
                    data = response.json()
                    st.success("✅ API is healthy")
                    st.json(data)
                else:
                    st.error("❌ API not responding")
            except:
                st.error("❌ Cannot reach API")
    
    with col2:
        st.subheader("📁 Data Files")
        
        for name, filepath in data_files.items():
            if filepath.exists():
                df = pd.read_csv(filepath)
                st.metric(name, f"{len(df):,} rows")
            else:
                st.metric(name, "No data")
    
    st.subheader("🔧 Quick Actions")
    
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        if st.button("🔄 Retrain Models Now", use_container_width=True):
            with st.spinner("Retraining models..."):
                try:
                    result = subprocess.run(
                        [sys.executable, "scripts/auto_retrain.py", "--once"],
                        capture_output=True,
                        text=True,
                        timeout=300
                    )
                    if result.returncode == 0:
                        st.success("✅ Retrain complete!")
                    else:
                        st.warning("⚠️ Completed with warnings")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    
    with col_b:
        if st.button("📊 View Logs", use_container_width=True):
            log_file = Path("logs/app.log")
            if log_file.exists():
                with open(log_file) as f:
                    logs = f.readlines()[-50:]
                st.code(''.join(logs))
            else:
                st.info("No logs available")
    
    with col_c:
        if st.button("🗑️ Clear Cache", use_container_width=True):
            st.cache_data.clear()
            st.success("✅ Cache cleared")


st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 1rem;'>
    <p><strong>ML-Powered Product Search System</strong></p>
    <p>Built with Streamlit • FastAPI • BERT • LightGBM • FAISS</p>
</div>
""", unsafe_allow_html=True)
