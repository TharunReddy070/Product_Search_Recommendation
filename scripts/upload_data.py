import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import shutil
from datetime import datetime
from src.utils import setup_logger


class DataUploader:
    
    def __init__(self):
        self.logger = setup_logger("data_upload")
        self.raw_dir = Path("data/raw")
        self.backup_dir = Path("data/backups")
        self.backup_dir.mkdir(exist_ok=True)
    
    def backup_existing_data(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self.backup_dir / timestamp
        backup_path.mkdir(exist_ok=True)
        
        for file in self.raw_dir.glob("*.csv"):
            shutil.copy2(file, backup_path / file.name)
            self.logger.info(f"Backed up {file.name} to {backup_path}")
        
        return backup_path
    
    def upload_file(self, source_path: str, filename: str):
        source = Path(source_path)
        
        if not source.exists():
            self.logger.error(f"Source file not found: {source}")
            return False
        
        if not filename.endswith('.csv'):
            self.logger.error("Only CSV files are supported")
            return False
        
        if filename not in ['products.csv', 'users.csv', 'interactions.csv', 'queries.csv']:
            self.logger.error(f"Invalid filename: {filename}")
            self.logger.error("Must be one of: products.csv, users.csv, interactions.csv, queries.csv")
            return False
        
        dest = self.raw_dir / filename
        
        if dest.exists():
            self.backup_existing_data()
        
        shutil.copy2(source, dest)
        self.logger.info(f"Uploaded {filename} to {dest}")
        self.logger.info("Auto-retrain will detect this change and retrain models")
        
        return True
    
    def validate_csv(self, filepath: str) -> bool:
        import pandas as pd
        
        try:
            df = pd.read_csv(filepath)
            self.logger.info(f"CSV valid: {len(df)} rows, {len(df.columns)} columns")
            return True
        except Exception as e:
            self.logger.error(f"Invalid CSV: {str(e)}")
            return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Upload new data files")
    parser.add_argument('source', help='Path to source CSV file')
    parser.add_argument('--filename', required=True, 
                       choices=['products.csv', 'users.csv', 'interactions.csv', 'queries.csv'],
                       help='Target filename')
    parser.add_argument('--validate', action='store_true',
                       help='Validate CSV before uploading')
    args = parser.parse_args()
    
    uploader = DataUploader()
    
    if args.validate:
        if not uploader.validate_csv(args.source):
            print("Validation failed. Upload aborted.")
            exit(1)
    
    if uploader.upload_file(args.source, args.filename):
        print("Upload successful!")
        print("The auto-retrain service will detect this change and retrain models.")
    else:
        print("Upload failed!")
        exit(1)
