from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import pandas as pd
import shutil
from datetime import datetime

router = APIRouter()

RAW_DIR = Path("data/raw")
BACKUP_DIR = Path("data/backups")
BACKUP_DIR.mkdir(exist_ok=True)

ALLOWED_FILES = {
    'products': ['product_id', 'name', 'category', 'brand', 'price', 'description'],
    'users': ['user_id', 'age', 'gender', 'location', 'signup_date'],
    'interactions': ['user_id', 'product_id', 'interaction_type', 'timestamp'],
}


@router.post("/upload/{data_type}")
async def upload_data(data_type: str, file: UploadFile = File(...)):
    
    if data_type not in ALLOWED_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid data_type. Must be one of: {list(ALLOWED_FILES.keys())}"
        )
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        df = pd.read_csv(file.file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {str(e)}")
    
    required_columns = ALLOWED_FILES[data_type]
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {missing_columns}"
        )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / timestamp
    backup_path.mkdir(exist_ok=True)
    
    target_file = RAW_DIR / f"{data_type}.csv"
    if target_file.exists():
        shutil.copy2(target_file, backup_path / f"{data_type}.csv")
    
    df.to_csv(target_file, index=False)
    
    return {
        "message": "File uploaded successfully",
        "data_type": data_type,
        "rows": len(df),
        "columns": len(df.columns),
        "backup_created": str(backup_path),
        "note": "Auto-retrain will detect this change and retrain models"
    }


@router.get("/upload/status")
async def upload_status():
    files_status = {}
    
    for data_type in ALLOWED_FILES.keys():
        filepath = RAW_DIR / f"{data_type}.csv"
        if filepath.exists():
            df = pd.read_csv(filepath)
            files_status[data_type] = {
                "exists": True,
                "rows": len(df),
                "last_modified": datetime.fromtimestamp(filepath.stat().st_mtime).isoformat()
            }
        else:
            files_status[data_type] = {"exists": False}
    
    return files_status
