import sys
from pathlib import Path

def test_imports():
    print("Testing package imports...")
    
    required_packages = [
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'Scikit-learn'),
        ('lightgbm', 'LightGBM'),
        ('sentence_transformers', 'Sentence Transformers'),
        ('fastapi', 'FastAPI'),
        ('streamlit', 'Streamlit'),
        ('nltk', 'NLTK'),
        ('yaml', 'PyYAML'),
    ]
    
    optional_packages = [
        ('faiss', 'FAISS'),
        ('xgboost', 'XGBoost'),
        ('surprise', 'Surprise'),
        ('implicit', 'Implicit'),
    ]
    
    results = {'required': [], 'optional': []}
    
    for module, name in required_packages:
        try:
            __import__(module)
            results['required'].append((name, True, None))
            print(f"  - {name}: OK")
        except ImportError as e:
            results['required'].append((name, False, str(e)))
            print(f"  - {name}: FAILED - {e}")
    
    print("\nTesting optional packages...")
    for module, name in optional_packages:
        try:
            __import__(module)
            results['optional'].append((name, True, None))
            print(f"  - {name}: OK")
        except ImportError:
            results['optional'].append((name, False, "Not installed"))
            print(f"  - {name}: Not installed (optional)")
    
    return results


def test_directory_structure():
    print("\nTesting directory structure...")
    
    project_root = Path(__file__).parent.parent
    
    required_dirs = [
        'data/raw', 'data/processed', 'data/models',
        'src/data', 'src/features', 'src/models', 'src/evaluation', 'src/api', 'src/utils',
        'ui', 'scripts', 'config',
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            print(f"  - {dir_path}: OK")
        else:
            print(f"  - {dir_path}: MISSING")
            all_exist = False
    
    return all_exist


def test_config():
    print("\nTesting configuration...")
    
    project_root = Path(__file__).parent.parent
    config_path = project_root / 'config' / 'config.yaml'
    
    if not config_path.exists():
        print(f"  Config file not found: {config_path}")
        return False
    
    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['data', 'features', 'models', 'api', 'ui']
        for key in required_keys:
            if key in config:
                print(f"  - Config section '{key}': OK")
            else:
                print(f"  - Config section '{key}': MISSING")
                return False
        
        return True
    except Exception as e:
        print(f"  Error loading config: {e}")
        return False


def test_nltk_data():
    print("\nTesting NLTK data...")
    
    try:
        import nltk
        
        required_data = [('corpora/stopwords', 'stopwords'), ('corpora/wordnet', 'wordnet')]
        
        all_downloaded = True
        for path, name in required_data:
            try:
                nltk.data.find(path)
                print(f"  - {name}: OK")
            except LookupError:
                print(f"  - {name}: Not downloaded")
                all_downloaded = False
        
        if not all_downloaded:
            print("\n  Run: python -c \"import nltk; nltk.download('stopwords'); nltk.download('wordnet')\"")
        
        return all_downloaded
    except Exception as e:
        print(f"  Error: {e}")
        return False


def test_python_version():
    print("\nTesting Python version...")
    
    version = sys.version_info
    print(f"  Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print(f"  Version OK (3.8+ required)")
        return True
    else:
        print(f"  Python 3.8+ required, you have {version.major}.{version.minor}")
        return False


def main():
    print("="*60)
    print("RUNNING SYSTEM TESTS")
    print("="*60)
    
    results = {
        'python_version': test_python_version(),
        'imports': test_imports(),
        'directories': test_directory_structure(),
        'config': test_config(),
        'nltk_data': test_nltk_data(),
    }
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    all_passed = True
    
    if results['python_version']:
        print("- Python version: OK")
    else:
        print("- Python version: FAILED")
        all_passed = False
    
    required_failed = [name for name, success, _ in results['imports']['required'] if not success]
    if not required_failed:
        print("- Required packages: OK")
    else:
        print(f"- Missing required packages: {', '.join(required_failed)}")
        all_passed = False
    
    optional_failed = [name for name, success, _ in results['imports']['optional'] if not success]
    if optional_failed:
        print(f"- Optional packages not installed: {', '.join(optional_failed)}")
    
    if results['directories']:
        print("- Directory structure: OK")
    else:
        print("- Directory structure: SOME MISSING")
        all_passed = False
    
    if results['config']:
        print("- Configuration file: OK")
    else:
        print("- Configuration file: FAILED")
        all_passed = False
    
    if results['nltk_data']:
        print("- NLTK data: OK")
    else:
        print("- NLTK data: MISSING")
        all_passed = False
    
    print("\n" + "="*60)
    if all_passed:
        print("ALL TESTS PASSED!")
        print("\nYou're ready to run:")
        print("  python scripts/generate_data.py")
        print("  python scripts/train_pipeline.py")
    else:
        print("SOME TESTS FAILED")
        print("\nPlease fix the issues above before proceeding.")
    print("="*60)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
