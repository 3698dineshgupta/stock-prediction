#!/usr/bin/env python3
"""
Data preparation utility for stock predictor
Helps download and prepare stock data from Yahoo Finance
"""

import os
import sys
import argparse
import pandas as pd
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_yahoo_finance(symbol, start_date, end_date):
    """
    Download stock data from Yahoo Finance using pandas_datareader
    
    Args:
        symbol: Stock symbol
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
    
    Returns:
        DataFrame with stock data
    """
    try:
        import pandas_datareader as pdr
    except ImportError:
        logger.error("pandas_datareader not installed")
        logger.info("Install it with: pip install pandas-datareader")
        return None
    
    try:
        logger.info(f"Downloading {symbol} from {start_date} to {end_date}...")
        df = pdr.get_data_yahoo(symbol, start=start_date, end=end_date)
        
        if df.empty:
            logger.error(f"No data retrieved for {symbol}")
            return None
        
        logger.info(f"Downloaded {len(df)} rows for {symbol}")
        return df
    
    except Exception as e:
        logger.error(f"Error downloading {symbol}: {str(e)}")
        return None


def prepare_csv(df, output_path):
    """
    Prepare and save DataFrame to CSV with proper format
    
    Args:
        df: Input DataFrame
        output_path: Output file path
    """
    try:
        # Reset index to make Date a column
        df = df.reset_index()
        
        # Ensure required columns exist
        required_cols = ['Date', 'Close']
        optional_cols = ['Open', 'High', 'Low', 'Volume', 'Adj Close']
        
        # Check for required columns
        if 'Close' not in df.columns:
            if 'Adj Close' in df.columns:
                df['Close'] = df['Adj Close']
            else:
                logger.error("No Close price column found")
                return False
        
        # Select columns to keep
        cols_to_keep = ['Date', 'Close']
        for col in optional_cols:
            if col in df.columns and col != 'Close':
                cols_to_keep.append(col)
        
        df = df[cols_to_keep]
        
        # Remove any rows with NaN values
        df = df.dropna()
        
        # Sort by date
        df = df.sort_values('Date')
        
        # Save to CSV
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        
        logger.info(f"Saved {len(df)} rows to {output_path}")
        return True
    
    except Exception as e:
        logger.error(f"Error preparing CSV: {str(e)}")
        return False


def download_symbol(symbol, years=3, output_dir='dataset/stocks'):
    """
    Download and prepare data for a single symbol
    
    Args:
        symbol: Stock symbol
        years: Number of years of historical data
        output_dir: Output directory for CSV
    
    Returns:
        bool: Success status
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years*365)
    
    df = download_yahoo_finance(
        symbol,
        start_date.strftime('%Y-%m-%d'),
        end_date.strftime('%Y-%m-%d')
    )
    
    if df is None:
        return False
    
    output_path = os.path.join(output_dir, f"{symbol}.csv")
    return prepare_csv(df, output_path)


def download_multiple_symbols(symbols, years=3, output_dir='dataset/stocks'):
    """
    Download data for multiple symbols
    
    Args:
        symbols: List of stock symbols
        years: Number of years of historical data
        output_dir: Output directory for CSVs
    """
    logger.info(f"Downloading data for {len(symbols)} symbols...")
    
    success_count = 0
    fail_count = 0
    
    for i, symbol in enumerate(symbols, 1):
        logger.info(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
        
        if download_symbol(symbol, years=years, output_dir=output_dir):
            success_count += 1
        else:
            fail_count += 1
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Download complete!")
    logger.info(f"Success: {success_count}, Failed: {fail_count}")
    logger.info(f"{'='*60}")


def create_metadata_file(output_dir='dataset/stocks', meta_file='dataset/symbol_valid_meta.csv'):
    """
    Create metadata file from available CSV files
    
    Args:
        output_dir: Directory containing CSV files
        meta_file: Output metadata file path
    """
    try:
        if not os.path.exists(output_dir):
            logger.error(f"Directory not found: {output_dir}")
            return False
        
        csv_files = [f for f in os.listdir(output_dir) if f.endswith('.csv')]
        
        if not csv_files:
            logger.warning("No CSV files found")
            return False
        
        symbols = [f.replace('.csv', '') for f in csv_files]
        
        df = pd.DataFrame({'Symbol': sorted(symbols)})
        
        os.makedirs(os.path.dirname(meta_file), exist_ok=True)
        df.to_csv(meta_file, index=False)
        
        logger.info(f"Created metadata file with {len(symbols)} symbols")
        return True
    
    except Exception as e:
        logger.error(f"Error creating metadata file: {str(e)}")
        return False


def validate_csv(file_path):
    """
    Validate a CSV file format
    
    Args:
        file_path: Path to CSV file
    
    Returns:
        tuple: (is_valid, error_message)
    """
    try:
        df = pd.read_csv(file_path)
        
        # Check for Close column
        close_cols = ['Close', 'close', 'CLOSE', 'Adj Close']
        has_close = any(col in df.columns for col in close_cols)
        
        if not has_close:
            return False, f"Missing Close column. Found: {', '.join(df.columns)}"
        
        # Check data size
        if len(df) < 100:
            return False, f"Only {len(df)} rows (recommend 100+ for training)"
        
        # Check for NaN values in Close
        close_col = next(col for col in close_cols if col in df.columns)
        nan_count = df[close_col].isna().sum()
        
        if nan_count > 0:
            return False, f"Found {nan_count} NaN values in Close column"
        
        return True, f"Valid format: {len(df)} rows, columns: {', '.join(df.columns)}"
    
    except Exception as e:
        return False, f"Error reading file: {str(e)}"


def main():
    parser = argparse.ArgumentParser(description='Stock data preparation utility')
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Download command
    download_parser = subparsers.add_parser('download', help='Download stock data')
    download_parser.add_argument('--symbol', type=str, help='Single stock symbol to download')
    download_parser.add_argument('--symbols', type=str, help='Comma-separated list of symbols')
    download_parser.add_argument('--file', type=str, help='File containing symbols (one per line)')
    download_parser.add_argument('--years', type=int, default=3, help='Years of historical data (default: 3)')
    download_parser.add_argument('--output', type=str, default='dataset/stocks', help='Output directory')
    
    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate CSV format')
    validate_parser.add_argument('file', type=str, help='CSV file to validate')
    
    # Metadata command
    subparsers.add_parser('metadata', help='Create metadata file from available CSVs')
    
    args = parser.parse_args()
    
    if args.command == 'download':
        symbols = []
        
        if args.symbol:
            symbols = [args.symbol.upper()]
        elif args.symbols:
            symbols = [s.strip().upper() for s in args.symbols.split(',')]
        elif args.file:
            try:
                with open(args.file, 'r') as f:
                    symbols = [line.strip().upper() for line in f if line.strip()]
            except Exception as e:
                logger.error(f"Error reading file: {str(e)}")
                sys.exit(1)
        else:
            logger.error("Please specify --symbol, --symbols, or --file")
            sys.exit(1)
        
        download_multiple_symbols(symbols, years=args.years, output_dir=args.output)
        create_metadata_file(output_dir=args.output)
    
    elif args.command == 'validate':
        is_valid, message = validate_csv(args.file)
        
        if is_valid:
            logger.info(f"✓ {args.file}: {message}")
            sys.exit(0)
        else:
            logger.error(f"✗ {args.file}: {message}")
            sys.exit(1)
    
    elif args.command == 'metadata':
        if create_metadata_file():
            sys.exit(0)
        else:
            sys.exit(1)
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)