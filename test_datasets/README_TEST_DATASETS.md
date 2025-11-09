# Test Datasets for UI Upload Testing

## 📁 Available Test Files

### **Scenario 1: Unstructured Description (NLP Extraction)**
**File:** `scenario1_unstructured_description.csv`

**What it tests:** NLP extraction from product descriptions

**Expected behavior:**
- Extracts: storage, color, screen_size, processor, warranty, ram
- Shows extracted features in validation report
- New columns appear in the data

**Example:**
```
Description: "iPhone 14 Pro Max 256GB Purple 6.7inch OLED A16 Bionic 1 year warranty"
Extracted: storage=256GB, color=purple, screen_size=6.7, processor=A16 Bionic, warranty=1
```

**Columns:** product_id, name, category, brand, price, description
**Rows:** 10 products (Electronics)

---

### **Scenario 2: Extra Columns (Dynamic Schema)**
**File:** `scenario2_extra_columns.csv`

**What it tests:** Handling extra columns not in standard schema

**Expected behavior:**
- Maps: id→product_id, product_name→name, cost→price
- Identifies extra columns: warranty_years, eco_rating, supplier_id, manufacturer_country, stock_quantity
- In DYNAMIC mode: Stores all columns, displays only standard in UI
- Shows warning: "Extra columns kept for model improvement"

**Standard columns:** product_id, name, category, brand, price, description
**Extra columns:** warranty_years, eco_rating, supplier_id, manufacturer_country, stock_quantity
**Rows:** 10 products (Sports & Clothing)

---

### **Scenario 3: Missing Columns (Smart Defaults)**
**File:** `scenario3_missing_columns.csv`

**What it tests:** Handling incomplete data with smart defaults

**Expected behavior:**
- Detects missing: category, brand, description
- Auto-generates:
  - category: Guessed from product name (e.g., "Gaming Laptop" → "Electronics")
  - brand: "Generic"
  - description: "Product: {name}"
- Shows warning: "Missing columns filled with smart defaults"

**Provided columns:** product_id, name, price (only 3 columns!)
**Missing columns:** category, brand, description
**Rows:** 10 products (Mixed categories)

---

### **Additional Datasets**

#### **Users Dataset**
**File:** `users_new.csv`

**What it tests:** User data upload and auto-retrain

**Columns:** user_id, age, gender, location, signup_date
**Rows:** 12 new users
**Expected:** Adds to existing users, triggers collaborative filtering retrain

---

#### **Interactions Dataset**
**File:** `interactions_new.csv`

**What it tests:** Interaction data upload and recommendation updates

**Columns:** user_id, product_id, interaction_type, timestamp
**Rows:** 20 new interactions
**Expected:** Updates user-item matrix, improves recommendations

---

## 🧪 Testing Steps

### **Step 1: Start the System**
```powershell
# Terminal 1: Start API
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Start UI
streamlit run ui/app.py
```

### **Step 2: Open UI**
Navigate to: http://localhost:8501

### **Step 3: Upload Test Files**

#### **Test Scenario 1: NLP Extraction**
1. Go to **Tab 1: Data Upload & Management**
2. Select **Data Type:** Products
3. Upload: `scenario1_unstructured_description.csv`
4. **Expected Results:**
   - ✅ Validation success
   - ✅ Shows: "NLP extracted features: ['storage', 'color', 'screen_size', 'processor', 'warranty']"
   - ✅ Data uploaded with extracted columns
   - ✅ Auto-retrain triggered
   - ✅ Dashboard updates with new product count

#### **Test Scenario 2: Extra Columns**
1. Go to **Tab 1: Data Upload & Management**
2. Select **Data Type:** Products
3. Upload: `scenario2_extra_columns.csv`
4. **Expected Results:**
   - ✅ Validation success
   - ✅ Shows: "Extra columns kept for model improvement: ['warranty_years', 'eco_rating', 'supplier_id', 'manufacturer_country', 'stock_quantity']"
   - ✅ Shows: "Column mapping: id→product_id, product_name→name, cost→price"
   - ✅ UI displays only standard columns
   - ✅ All columns stored in database
   - ✅ Auto-retrain triggered

#### **Test Scenario 3: Missing Columns**
1. Go to **Tab 1: Data Upload & Management**
2. Select **Data Type:** Products
3. Upload: `scenario3_missing_columns.csv`
4. **Expected Results:**
   - ✅ Validation success
   - ✅ Shows: "Missing columns filled with smart defaults: ['category', 'brand', 'description']"
   - ✅ category auto-guessed from name (Gaming Laptop → Electronics)
   - ✅ brand filled with "Generic"
   - ✅ description filled with "Product: {name}"
   - ✅ Auto-retrain triggered

#### **Test Users Upload**
1. Go to **Tab 1: Data Upload & Management**
2. Select **Data Type:** Users
3. Upload: `users_new.csv`
4. **Expected Results:**
   - ✅ 12 new users added
   - ✅ Dashboard shows updated user count
   - ✅ Auto-retrain triggered

#### **Test Interactions Upload**
1. Go to **Tab 1: Data Upload & Management**
2. Select **Data Type:** Interactions
3. Upload: `interactions_new.csv`
4. **Expected Results:**
   - ✅ 20 new interactions added
   - ✅ Dashboard shows updated interaction count
   - ✅ Collaborative filtering retrained
   - ✅ Recommendations updated

### **Step 4: Verify Dashboard Updates**

#### **Check Tab 4: System Status**
- **Data Statistics** section should show:
  - Products: Original count + 30 (10 from each scenario)
  - Users: Original count + 12
  - Interactions: Original count + 20

#### **Check Tab 2: Product Search**
- Search for: "iPhone"
- Should find products from scenario1_unstructured_description.csv
- Search for: "Running Shoes"
- Should find product from scenario2_extra_columns.csv
- Search for: "Gaming Laptop"
- Should find product from scenario3_missing_columns.csv

#### **Check Tab 3: Recommendations**
- Select User ID: U5001
- Should show recommendations based on their interactions
- Should include products they viewed/purchased

---

## 🎯 What to Look For

### **Success Indicators:**
✅ **Upload completes without errors**
✅ **Validation report shows correct scenario handling**
✅ **Dashboard counts update immediately**
✅ **Auto-retrain triggers (check logs in Tab 4)**
✅ **Search finds new products**
✅ **Recommendations include new data**

### **Expected Warnings (These are NORMAL):**
⚠️ "NLP extracted features: [...]" - Scenario 1 working
⚠️ "Extra columns kept for model improvement: [...]" - Scenario 2 working
⚠️ "Missing columns filled with smart defaults: [...]" - Scenario 3 working

### **Red Flags (Should NOT happen):**
❌ Upload fails with error
❌ Dashboard doesn't update
❌ Search doesn't find new products
❌ Auto-retrain doesn't trigger

---

## 📊 Expected Dashboard Changes

| Metric | Before Upload | After All Uploads | Change |
|--------|--------------|-------------------|--------|
| **Products** | ~10,000 | ~10,030 | +30 |
| **Users** | ~5,000 | ~5,012 | +12 |
| **Interactions** | ~50,000 | ~50,020 | +20 |
| **Last Retrain** | Previous time | Current time | Updated |

---

## 🔍 Detailed Validation Checks

### **After uploading scenario1_unstructured_description.csv:**
```python
# Check if NLP extracted columns exist:
- storage column should have values: 256gb, 512gb, 128gb, etc.
- color column should have: purple, black, silver, blue, red
- screen_size column should have: 6.7, 15.6, 11, 1.9, 3, etc.
- processor column should have: a16 bionic, i7, snapdragon 8 gen1, etc.
```

### **After uploading scenario2_extra_columns.csv:**
```python
# Check if extra columns are stored:
- warranty_years: 0, 1, 2, 3
- eco_rating: A++, A+, A, B+, B
- supplier_id: SUP001, SUP002, SUP003, SUP004, SUP005
- manufacturer_country: Vietnam, Bangladesh, India, China, USA, Taiwan
- stock_quantity: 50-500
```

### **After uploading scenario3_missing_columns.csv:**
```python
# Check if smart defaults were applied:
- category for "Gaming Laptop" should be "Electronics"
- category for "Running Shoes" should be "Clothing"
- category for "Coffee Maker" should be "Uncategorized" or "Home"
- brand should be "Generic" for all
- description should be "Product: {name}"
```

---

## 🚀 Quick Test Command

Run this after starting the system to verify everything works:

```powershell
# Upload all test files via API (alternative to UI)
python scripts/upload_data.py --file test_datasets/scenario1_unstructured_description.csv --type products
python scripts/upload_data.py --file test_datasets/scenario2_extra_columns.csv --type products
python scripts/upload_data.py --file test_datasets/scenario3_missing_columns.csv --type products
python scripts/upload_data.py --file test_datasets/users_new.csv --type users
python scripts/upload_data.py --file test_datasets/interactions_new.csv --type interactions
```

---

## 📝 Testing Checklist

- [ ] System started (API + UI running)
- [ ] UI accessible at http://localhost:8501
- [ ] Scenario 1 file uploaded successfully
- [ ] Scenario 2 file uploaded successfully
- [ ] Scenario 3 file uploaded successfully
- [ ] Users file uploaded successfully
- [ ] Interactions file uploaded successfully
- [ ] Dashboard counts updated
- [ ] Search finds new products
- [ ] Recommendations updated
- [ ] Auto-retrain triggered for all uploads
- [ ] No errors in Tab 4 logs

---

## 🎓 Interview Demo Script

**Interviewer:** "How does your system handle real-world data inconsistencies?"

**You:** "Let me show you with live examples..."

1. **Open UI → Tab 1**
2. **Upload scenario1_unstructured_description.csv**
   - "See how it extracts storage, color, screen size from descriptions using NLP"
   
3. **Upload scenario2_extra_columns.csv**
   - "Notice the extra columns like warranty_years, eco_rating - we store them for model improvement but keep the UI clean"
   
4. **Upload scenario3_missing_columns.csv**
   - "This data has only 3 columns - watch how it auto-generates category, brand, and description"

5. **Go to Tab 4 → Check logs**
   - "Auto-retrain triggered automatically for all uploads"

6. **Go to Tab 2 → Search for 'laptop'**
   - "All uploaded products are now searchable"

**Result:** 🎉 **Interviewer impressed!**

---

## ✅ Success Criteria

All tests pass if:
1. ✅ All files upload without errors
2. ✅ Validation reports show correct scenario handling
3. ✅ Dashboard updates with new counts
4. ✅ Auto-retrain completes successfully
5. ✅ Search works for new products
6. ✅ Recommendations reflect new data
7. ✅ No errors in system logs

**Ready to test? Start the system and upload these files!** 🚀
