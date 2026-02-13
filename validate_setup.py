#!/usr/bin/env python3
"""
System validation and health check script
Run this to verify your stock predictor setup is correct
"""

import os
import sys
import pandas as pd
from pathlib import Path
import importlib.util

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_header(text):
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text.center(60)}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.RESET}\n")

def print_success(text):
    print(f"{Colors.GREEN}✓ {text}{Colors.RESET}")

def print_error(text):
    print(f"{Colors.RED}✗ {text}{Colors.RESET}")

def print_warning(text):
    print(f"{Colors.YELLOW}⚠ {text}{Colors.RESET}")

def print_info(text):
    print(f"{Colors.BLUE}ℹ {text}{Colors.RESET}")

def check_python_version():
    """Check Python version"""
    print_info("Checking Python version...")
    version = sys.version_info
    
    if version.major == 3 and version.minor >= 8:
        print_success(f"Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print_error(f"Python {version.major}.{version.minor}.{version.micro} (requires 3.8+)")
        return False

def check_dependencies():
    """Check if required packages are installed"""
    print_info("Checking dependencies...")
    
    required = {
        'flask': 'Flask',
        'tensorflow': 'TensorFlow',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'sklearn': 'Scikit-learn',
        'requests': 'Requests',
        'dotenv': 'Python-dotenv',
        'matplotlib': 'Matplotlib'
    }
    
    all_installed = True
    
    for module, name in required.items():
        spec = importlib.util.find_spec(module)
        if spec is not None:
            print_success(f"{name} installed")
        else:
            print_error(f"{name} not installed")
            all_installed = False
    
    return all_installed

def check_directory_structure():
    """Check if required directories exist"""
    print_info("Checking directory structure...")
    
    required_dirs = [
        'dataset/stocks',
        'models',
        'templates',
        'static',
        'utils'
    ]
    
    all_exist = True
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print_success(f"Directory exists: {dir_path}")
        else:
            print_error(f"Directory missing: {dir_path}")
            all_exist = False
    
    return all_exist

def check_required_files():
    """Check if required files exist"""
    print_info("Checking required files...")
    
    required_files = [
        'app.py',
        'train_lstm.py',
        'utils/finnhub_api.py',
        'templates/index.html',
        'static/style.css',
        'static/chart.js',
        'requirements.txt'
    ]
    
    all_exist = True
    
    for file_path in required_files:
        if os.path.exists(file_path):
            print_success(f"File exists: {file_path}")
        else:
            print_error(f"File missing: {file_path}")
            all_exist = False
    
    return all_exist

def check_env_file():
    """Check environment configuration"""
    print_info("Checking environment configuration...")
    
    if os.path.exists('.env'):
        print_success(".env file exists")
        
        # Try to load and check API key
        try:
            from dotenv import load_dotenv
            load_dotenv()
            
            api_key = os.getenv('FINNHUB_API_KEY', '')
            if api_key and api_key != 'your_api_key_here':
                print_success("Finnhub API key configured")
                return True
            else:
                print_warning("Finnhub API key not set or using default value")
                print_info("  Live prices and sentiment will not be available")
                return True
        except Exception as e:
            print_warning(f"Could not validate API key: {str(e)}")
            return True
    else:
        print_warning(".env file not found")
        print_info("  Create .env from .env.example and add your Finnhub API key")
        return False

def check_dataset():
    """Check dataset availability"""
    print_info("Checking dataset...")
    
    stocks_dir = 'dataset/stocks'
    meta_file = 'dataset/symbol_valid_meta.csv'
    
    if not os.path.exists(stocks_dir):
        print_error(f"Dataset directory not found: {stocks_dir}")
        return False
    
    csv_files = [f for f in os.listdir(stocks_dir) if f.endswith('.csv')]
    
    if len(csv_files) == 0:
        print_error("No CSV files found in dataset/stocks/")
        print_info("  Add historical stock data CSVs to dataset/stocks/")
        return False
    else:
        print_success(f"Found {len(csv_files)} stock data files")
    
    # Check a sample file
    sample_file = os.path.join(stocks_dir, csv_files[0])
    try:
        df = pd.read_csv(sample_file)
        
        # Check for Close column
        close_cols = ['Close', 'close', 'CLOSE', 'Adj Close']
        has_close = any(col in df.columns for col in close_cols)
        
        if has_close:
            print_success(f"Sample file {csv_files[0]} has valid format")
            print_info(f"  Columns: {', '.join(df.columns.tolist())}")
            print_info(f"  Rows: {len(df)}")
            
            if len(df) < 60:
                print_warning(f"  Sample file has only {len(df)} rows (recommend 100+)")
        else:
            print_error(f"Sample file {csv_files[0]} missing 'Close' column")
            print_info(f"  Found columns: {', '.join(df.columns.tolist())}")
            return False
    except Exception as e:
        print_error(f"Error reading sample file: {str(e)}")
        return False
    
    # Check metadata file
    if os.path.exists(meta_file):
        print_success("Symbol metadata file exists")
    else:
        print_warning("Symbol metadata file not found")
        print_info("  Creating from available CSV files...")
        
        try:
            symbols = [f.replace('.csv', '') for f in csv_files]
            meta_df = pd.DataFrame({'Symbol': symbols})
            os.makedirs('dataset', exist_ok=True)
            meta_df.to_csv(meta_file, index=False)
            print_success(f"Created {meta_file} with {len(symbols)} symbols")
        except Exception as e:
            print_warning(f"Could not create metadata file: {str(e)}")
    
    return True

def check_models():
    """Check trained models"""
    print_info("Checking trained models...")
    
    models_dir = 'models'
    
    if not os.path.exists(models_dir):
        print_warning("Models directory not found")
        os.makedirs(models_dir, exist_ok=True)
        print_success("Created models directory")
    
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]
    
    if len(model_files) == 0:
        print_warning("No trained models found")
        print_info("  Train models using: python train_lstm.py --all")
        return False
    else:
        print_success(f"Found {len(model_files)} trained models")
        for model in model_files[:5]:  # Show first 5
            print_info(f"  • {model}")
        if len(model_files) > 5:
            print_info(f"  ... and {len(model_files) - 5} more")
        return True

def check_api_connectivity():
    """Check if Finnhub API is accessible"""
    print_info("Testing Finnhub API connectivity...")
    
    try:
        from utils.finnhub_api import validate_api_key
        
        if validate_api_key():
            print_success("Finnhub API is accessible and API key is valid")
            return True
        else:
            print_warning("Finnhub API key validation failed")
            print_info("  Live prices and sentiment may not be available")
            return False
    except Exception as e:
        print_warning(f"Could not test API connectivity: {str(e)}")
        return False

def run_all_checks():
    """Run all validation checks"""
    print_header("Stock Predictor System Validation")
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Directory Structure", check_directory_structure),
        ("Required Files", check_required_files),
        ("Environment Config", check_env_file),
        ("Dataset", check_dataset),
        ("Trained Models", check_models),
        ("API Connectivity", check_api_connectivity)
    ]
    
    results = {}
    
    for name, check_func in checks:
        print_header(name)
        try:
            results[name] = check_func()
        except Exception as e:
            print_error(f"Check failed with error: {str(e)}")
            results[name] = False
    
    # Summary
    print_header("Validation Summary")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for name, result in results.items():
        if result:
            print_success(f"{name}: PASSED")
        else:
            print_error(f"{name}: FAILED")
    
    print(f"\n{Colors.BOLD}Results: {passed}/{total} checks passed{Colors.RESET}\n")
    
    if passed == total:
        print_success("All checks passed! Your system is ready to use.")
        print_info("\nNext steps:")
        print_info("  1. Train models: python train_lstm.py --all")
        print_info("  2. Run app: python app.py")
        print_info("  3. Open browser: http://localhost:5000")
    else:
        print_warning("Some checks failed. Please review the errors above.")
        print_info("\nCommon fixes:")
        print_info("  • Install dependencies: pip install -r requirements.txt")
        print_info("  • Add stock data to dataset/stocks/")
        print_info("  • Create .env file with Finnhub API key")
        print_info("  • Train models: python train_lstm.py --all")
    
    return passed == total

if __name__ == '__main__':
    try:
        success = run_all_checks()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Validation interrupted by user{Colors.RESET}")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n{Colors.RED}Validation failed with error: {str(e)}{Colors.RESET}")
        sys.exit(1)