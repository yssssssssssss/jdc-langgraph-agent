import pandas as pd
import numpy as np
import csv
from pathlib import Path
from typing import Tuple, List, Optional

def load_and_prepare_data(data_file_path: str) -> Optional[Tuple[pd.DataFrame, List[str], List[str]]]:
    """
    Loads a data file (CSV or Excel), automatically detects the CSV separator,
    prepares the data for analysis, and identifies numeric and categorical columns.

    Args:
        data_file_path (str): The full path to the data file.

    Returns:
        Optional[Tuple[pd.DataFrame, List[str], List[str]]]: A tuple containing the prepared
        DataFrame, a list of numeric column names, and a list of categorical column names. 
        Returns None if loading fails.
    """
    print(f"[Data Loader] Loading data from: {data_file_path}")
    
    # 1. Load dataframe with auto-detection
    file_path = Path(data_file_path)
    df = None
    try:
        if file_path.suffix.lower() == '.csv':
            separator = ','  # Default separator
            try:
                with open(file_path, 'r', encoding='utf-8-sig') as f:
                    sample = f.read(4096)
                    if sample:
                        dialect = csv.Sniffer().sniff(sample, delimiters=',\t;|')
                        separator = dialect.delimiter
                        print(f"[Data Loader] Detected CSV separator: '{separator}'")
            except (csv.Error, UnicodeDecodeError):
                print("[Data Loader] Could not detect separator, using default ','.")
            
            df = pd.read_csv(file_path, encoding='utf-8-sig', sep=separator, engine='python')

        elif file_path.suffix.lower() in ('.xlsx', '.xls'):
            df = pd.read_excel(file_path)
        
        else:
            print(f"[Data Loader] Unsupported file type: {file_path.suffix}")
            return None

    except Exception as e:
        print(f"[Data Loader] Critical error while reading file: {e}")
        return None

    if df is None or df.empty:
        print("[Data Loader] Failed to load dataframe or file is empty.")
        return None

    print(f"[Data Loader] Initial data shape: {df.shape}")
    print(f"[Data Loader] Initial columns: {list(df.columns)}")

    # 2. Clean and prepare data
    # Clean BOM residual characters from column names
    df.columns = df.columns.str.replace('ï»¿', '', regex=False)

    # Coerce columns to numeric types where possible
    for col in df.columns:
        if df[col].dtype != 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # 3. Identify numeric columns for analysis
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclude ID-like columns from analysis
    final_numeric_cols = [col for col in numeric_cols if 'id' not in col.lower()]
    
    # 4. Identify categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"[Data Loader] Identified numeric columns for analysis: {final_numeric_cols}")
    print(f"[Data Loader] Identified categorical columns: {categorical_cols}")

    if not final_numeric_cols:
        print("[Data Loader] No suitable numeric columns found for analysis.")

    return df, final_numeric_cols, categorical_cols