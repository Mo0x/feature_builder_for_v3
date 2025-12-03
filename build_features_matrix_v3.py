# enhanced_build_features_matrix.py
# Creates feature matrices from raw data collected by record_live_data_v3.py
# with enhanced metrics for machine learning models

import pandas as pd
import numpy as np
import os
import glob
from datetime import datetime, timedelta
import argparse
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("feature_matrix")

# Default configuration
DEFAULT_SYMBOL = "BTCUSDT"
DEFAULT_LOG_DIR = os.path.join(os.path.expanduser("~"), "arbmeanie", "logs")
DEFAULT_OUTPUT_DIR = "features"
DEFAULT_EXCHANGES = ["bybit_futures", "hyperliquid", "binance_spot", "binance_futures"]
DEFAULT_TRADE_EXCHANGES = ["bybit_futures", "hyperliquid", "binance_futures"]

def list_available_dates(log_dir, symbol, exchanges):
    """List all available dates for which we have data"""
    # Use the first exchange as reference
    first_exchange = exchanges[0] if exchanges else "bybit_futures"
    exchange_path = os.path.join(log_dir, first_exchange, symbol, "orderbook", "*.csv.gz")
    files = sorted(glob.glob(exchange_path))
    if not files:
        # Try without gzip extension in case they're not compressed
        exchange_path = os.path.join(log_dir, first_exchange, symbol, "orderbook", "*.csv")
        files = sorted(glob.glob(exchange_path))
    
    dates = [os.path.basename(f).replace(".csv.gz", "").replace(".csv", "") for f in files]
    return dates

def load_orderbook(exchange, date, log_dir, symbol):
    """Load order book data for a specific exchange and date"""
    # Try compressed file first
    gzip_path = os.path.join(log_dir, exchange, symbol, "orderbook", f"{date}.csv.gz")
    csv_path = os.path.join(log_dir, exchange, symbol, "orderbook", f"{date}.csv")
    
    if os.path.exists(gzip_path):
        logger.info(f"Loading {exchange} orderbook for {date} (gzipped)")
        df = pd.read_csv(gzip_path, compression='gzip')
    elif os.path.exists(csv_path):
        logger.info(f"Loading {exchange} orderbook for {date}")
        df = pd.read_csv(csv_path)
    else:
        logger.warning(f"Missing: {exchange} orderbook for {date}")
        return None
    
    # Convert timestamps and sort
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)  # Remove timezone
    return df.sort_values('timestamp')

def load_trades(exchange, date, log_dir, symbol):
    """Load trade data for a specific exchange and date"""
    # Try compressed file first
    gzip_path = os.path.join(log_dir, exchange, symbol, "trades", f"{date}.csv.gz")
    csv_path = os.path.join(log_dir, exchange, symbol, "trades", f"{date}.csv")
    
    if os.path.exists(gzip_path):
        logger.info(f"Loading {exchange} trades for {date} (gzipped)")
        df = pd.read_csv(gzip_path, compression='gzip')
    elif os.path.exists(csv_path):
        logger.info(f"Loading {exchange} trades for {date}")
        df = pd.read_csv(csv_path)
    else:
        logger.warning(f"Missing: {exchange} trades for {date}")
        return None
    
    # Convert timestamps and sort
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)  # Remove timezone
    
    # Ensure side is lowercase for consistency
    if 'side' in df.columns:
        df['side'] = df['side'].str.lower()
    
    return df.sort_values('timestamp')

def load_trade_flow(exchange, date, log_dir, symbol):
    """Load trade flow aggregated data for a specific exchange and date"""
    # Try compressed file first
    gzip_path = os.path.join(log_dir, exchange, symbol, "trade_flow", f"{date}.csv.gz")
    csv_path = os.path.join(log_dir, exchange, symbol, "trade_flow", f"{date}.csv")
    
    if os.path.exists(gzip_path):
        logger.info(f"Loading {exchange} trade flow for {date} (gzipped)")
        df = pd.read_csv(gzip_path, compression='gzip')
    elif os.path.exists(csv_path):
        logger.info(f"Loading {exchange} trade flow for {date}")
        df = pd.read_csv(csv_path)
    else:
        logger.warning(f"Missing: {exchange} trade flow for {date}")
        return None
    
    # Convert timestamps and sort
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)  # Remove timezone
    return df.sort_values('timestamp')

def load_funding(exchange, date, log_dir, symbol):
    """Load funding rate data for a specific exchange and date"""
    # Try compressed file first
    gzip_path = os.path.join(log_dir, exchange, symbol, "funding", f"{date}.csv.gz")
    csv_path = os.path.join(log_dir, exchange, symbol, "funding", f"{date}.csv")
    
    try:
        if os.path.exists(gzip_path) and os.path.getsize(gzip_path) > 0:
            logger.info(f"Loading {exchange} funding for {date} (gzipped)")
            df = pd.read_csv(gzip_path, compression='gzip')
        elif os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
            logger.info(f"Loading {exchange} funding for {date}")
            df = pd.read_csv(csv_path)
        else:
            logger.warning(f"Missing or empty: {exchange} funding for {date}")
            return None
        
        # Check if the file has content
        if df.empty:
            logger.warning(f"Empty dataframe: {exchange} funding for {date}")
            return None
            
        # Convert timestamps and sort
        df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)  # Remove timezone
        return df.sort_values('timestamp')
    except Exception as e:
        logger.warning(f"Error loading {exchange} funding for {date}: {str(e)}")
        return None

def load_cross_exchange(date, log_dir, symbol):
    """Load cross-exchange data for a specific date"""
    # Try compressed file first
    gzip_path = os.path.join(log_dir, "all", symbol, "cross_exchange", f"{date}.csv.gz")
    csv_path = os.path.join(log_dir, "all", symbol, "cross_exchange", f"{date}.csv")
    
    if os.path.exists(gzip_path):
        logger.info(f"Loading cross-exchange data for {date} (gzipped)")
        df = pd.read_csv(gzip_path, compression='gzip')
    elif os.path.exists(csv_path):
        logger.info(f"Loading cross-exchange data for {date}")
        df = pd.read_csv(csv_path)
    else:
        logger.warning(f"Missing: cross-exchange data for {date}")
        return None
    
    # Convert timestamps and sort
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)  # Remove timezone
    return df.sort_values('timestamp')

def merge_orderbooks(base_df, dfs):
    """Merge orderbook data from multiple exchanges"""
    merged = base_df.copy()
    
    # Get the list of exchanges excluding the base exchange
    all_exchanges = list(dfs.keys())
    
    for ex in all_exchanges:
        if ex == all_exchanges[0]:  # Skip the base exchange
            continue
            
        df = dfs[ex]
        if df is not None:
            # Ensure timestamps are compatible
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)
            
            # Merge orderbook data
            try:
                merged = pd.merge_asof(
                    merged, df,
                    on="timestamp",
                    direction="nearest",
                    tolerance=pd.Timedelta("500ms"),
                    suffixes=("", f".{ex}")
                )
            except Exception as e:
                logger.error(f"Error merging orderbooks for {ex}: {str(e)}")
                # Try to debug the issue
                logger.info(f"Base timestamp dtype: {merged['timestamp'].dtype}")
                logger.info(f"{ex} timestamp dtype: {df['timestamp'].dtype}")
                # Continue without this exchange
    
    return merged

def add_return_features(df, windows=[5, 15, 30]):
    """Add step-based (row/tick) return and volatility features for different horizons"""
    result = df.copy()
    
    # Calculate returns
    for window in windows:
        # Forward returns (for prediction targets)
        if 'mid_price' in result.columns:
            try:
                # Calculate future returns
                result[f'mid_price_return_{window}s'] = result['mid_price'].pct_change(-window)
                
                # Historical realized volatility over the past <window> steps (not forward-looking)
                rolling_returns = result['mid_price'].pct_change().rolling(window)
                result[f'mid_price_volatility_{window}s'] = rolling_returns.std()
                # Temporary alias with clearer semantics for downstream consumers
                result[f'hist_vol_{window}_steps'] = result[f'mid_price_volatility_{window}s']
            except Exception as e:
                logger.error(f"Error calculating return features for window {window}s: {str(e)}")
    
    return result

def add_time_based_forward_returns(df, horizons_seconds=(5, 15, 30)):
    """Add time-based forward returns using true wall-clock horizons"""
    if 'timestamp' not in df.columns or 'mid_price' not in df.columns:
        logger.warning("Cannot add time-based returns without timestamp and mid_price columns")
        return df
    
    result = df.copy()
    
    # Prepare the base (current) snapshot
    base = result[['timestamp', 'mid_price']].copy()
    base['_original_index'] = base.index
    base['timestamp'] = pd.to_datetime(base['timestamp'], utc=True, errors='coerce')
    base = base.dropna(subset=['timestamp'])
    base = base.rename(columns={'mid_price': 'mid_price_now'}).sort_values('timestamp')
    if base.empty:
        logger.warning("No valid timestamps found for time-based return calculation")
        return result
    
    # Prepare the future snapshot template once to avoid repeated copies
    future_template = result[['timestamp', 'mid_price']].copy()
    future_template['timestamp'] = pd.to_datetime(future_template['timestamp'], utc=True, errors='coerce')
    future_template = future_template.dropna(subset=['timestamp']).sort_values('timestamp')
    if future_template.empty:
        logger.warning("No valid future timestamps found for time-based return calculation")
        return result
    
    for horizon in horizons_seconds:
        if horizon <= 0:
            logger.warning(f"Skipping non-positive horizon {horizon} seconds")
            continue
        
        future = future_template.copy()
        future['timestamp'] = future['timestamp'] - pd.Timedelta(seconds=horizon)
        future_col = f'mid_price_future_{horizon}s'
        future = future.rename(columns={'mid_price': future_col})
        
        try:
            merged = pd.merge_asof(
                base[['timestamp', '_original_index', 'mid_price_now']],
                future[['timestamp', future_col]],
                on='timestamp',
                direction='forward'
            )
            
            return_col = f'mid_price_return_sec_{horizon}'
            result[return_col] = np.nan
            valid_idx = merged['_original_index']
            result.loc[valid_idx, return_col] = (
                merged[future_col] / merged['mid_price_now'] - 1.0
            ).values
        except Exception as exc:
            logger.error(f"Error calculating {horizon}s time-based returns: {str(exc)}")
    
    return result

def add_past_returns(df, steps=(1, 5, 15)):
    """Add backward-looking step-based returns for short momentum features"""
    if 'mid_price' not in df.columns:
        logger.warning("Cannot add past returns without mid_price column")
        return df
    
    result = df.copy()
    for step in steps:
        if step <= 0:
            logger.warning(f"Skipping non-positive past return horizon {step}")
            continue
        result[f'ret_past_{step}_steps'] = result['mid_price'].pct_change(step)
    return result

def add_micro_deltas(df, exchanges=('binance_futures', 'hyperliquid', 'binance_spot', 'bybit_futures')):
    """Add first differences for imbalance/spread across available exchanges"""
    result = df.copy()
    
    if 'imbalance' in result.columns:
        result['d_imbalance_1'] = result['imbalance'].diff()
    if 'spread' in result.columns:
        result['d_spread_1'] = result['spread'].diff()
    
    for ex in exchanges:
        imbalance_col = f'imbalance.{ex}'
        spread_col = f'spread.{ex}'
        if imbalance_col in result.columns:
            result[f'd_imbalance_1.{ex}'] = result[imbalance_col].diff()
        if spread_col in result.columns:
            result[f'd_spread_1.{ex}'] = result[spread_col].diff()
    
    return result

def add_refresh_rate(df):
    """Add delta between consecutive updates in milliseconds"""
    if 'timestamp' not in df.columns:
        logger.warning("Cannot add refresh rate without timestamp column")
        return df
    
    result = df.copy()
    result['timestamp'] = pd.to_datetime(result['timestamp'], utc=True, errors='coerce')
    
    ordered = result[['timestamp']].copy()
    ordered['_original_index'] = ordered.index
    ordered = ordered.dropna(subset=['timestamp']).sort_values('timestamp')
    
    ordered['delta_ms'] = ordered['timestamp'].diff().dt.total_seconds() * 1000.0
    ordered.set_index('_original_index', inplace=True)
    
    result['delta_ms'] = np.nan
    result.loc[ordered.index, 'delta_ms'] = ordered['delta_ms']
    
    return result

def merge_trade_flow(base_df, trade_flow_dfs):
    """Merge trade flow metrics from multiple exchanges"""
    result = base_df.copy()
    
    for ex, df in trade_flow_dfs.items():
        if df is None:
            continue
        
        try:
            # Ensure timestamps are compatible
            df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)
            
            # Extract trade flow metrics
            flow_metrics = [
                'buy_volume_1s', 'sell_volume_1s', 'trade_count_1s', 'trade_imbalance_1s',
                'buy_volume_5s', 'sell_volume_5s', 'trade_count_5s', 'trade_imbalance_5s',
                'buy_volume_15s', 'sell_volume_15s', 'trade_count_15s', 'trade_imbalance_15s',
                'avg_trade_size_5s', 'avg_trade_size_15s'
            ]
            
            # Filter to only include columns that exist in the dataframe
            available_metrics = [col for col in flow_metrics if col in df.columns]
            
            if not available_metrics:
                logger.warning(f"No trade flow metrics found for {ex}")
                continue
                
            df_subset = df[['timestamp'] + available_metrics].copy()
            
            # Rename columns to include exchange name
            rename_dict = {col: f"{col}_{ex}" for col in available_metrics}
            df_subset = df_subset.rename(columns=rename_dict)
            
            # Merge with main dataframe
            result = pd.merge_asof(
                result, df_subset,
                on="timestamp",
                direction="nearest",
                tolerance=pd.Timedelta("500ms")
            )
        except Exception as e:
            logger.error(f"Error merging trade flow for {ex}: {str(e)}")
    
    return result

def merge_funding(base_df, funding_dfs):
    """Merge funding rate data from multiple exchanges"""
    result = base_df.copy()
    
    for ex, df in funding_dfs.items():
        if df is None:
            continue
        
        try:
            # Ensure timestamps are compatible
            df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)
            
            # Extract funding metrics
            funding_metrics = [
                'funding_rate', 'predicted_funding_rate', 'premium_index'
            ]
            
            # Filter to only include columns that exist in the dataframe
            available_metrics = [col for col in funding_metrics if col in df.columns]
            
            if not available_metrics:
                logger.warning(f"No funding metrics found for {ex}")
                continue
                
            df_subset = df[['timestamp'] + available_metrics].copy()
            
            # Rename columns to include exchange name
            rename_dict = {col: f"{col}.{ex}" for col in available_metrics}
            df_subset = df_subset.rename(columns=rename_dict)
            
            # Forward fill funding rates (they're updated infrequently)
            df_subset = df_subset.ffill()
            
            # Merge with main dataframe
            result = pd.merge_asof(
                result, df_subset,
                on="timestamp",
                direction="backward",  # Use the most recent funding rate
                tolerance=pd.Timedelta("4h")  # Funding rates typically update every 8 hours
            )
        except Exception as e:
            logger.error(f"Error merging funding data for {ex}: {str(e)}")
    
    return result

def merge_cross_exchange(base_df, cross_ex_df):
    """Merge cross-exchange metrics"""
    if cross_ex_df is None:
        return base_df
        
    result = base_df.copy()
    
    try:
        # Ensure timestamps are compatible
        cross_ex_df['timestamp'] = pd.to_datetime(cross_ex_df['timestamp']).dt.tz_localize(None)
        
        # Extract cross-exchange metrics
        cross_ex_metrics = [
            'binance_futures_mid', 'bybit_futures_mid', 'hyperliquid_mid', 'binance_spot_mid',
            'binance_futures_bybit_spread', 'binance_futures_hyperliquid_spread', 'spot_futures_basis',
            'binance_futures_bybit_imbalance_diff', 'binance_futures_hyperliquid_imbalance_diff'
        ]
        
        # Filter to only include columns that exist in the dataframe
        available_metrics = [col for col in cross_ex_metrics if col in cross_ex_df.columns]
        
        if not available_metrics:
            logger.warning("No cross-exchange metrics found")
            return result
        
        cross_ex_subset = cross_ex_df[['timestamp'] + available_metrics].copy()
        
        # Merge with main dataframe
        result = pd.merge_asof(
            result, cross_ex_subset,
            on="timestamp",
            direction="nearest",
            tolerance=pd.Timedelta("500ms")
        )
    except Exception as e:
        logger.error(f"Error merging cross-exchange data: {str(e)}")
    
    return result

def clean_dataframe(df):
    """Clean the dataframe by removing null values and ensuring all required columns exist"""
    try:
        # Keep only rows with valid mid price
        if 'mid_price' in df.columns:
            clean_df = df.dropna(subset=['mid_price'])
        else:
            logger.warning("No mid_price column found, keeping all rows")
            clean_df = df.copy()
        
        # Return columns to predict
        return_cols = [col for col in clean_df.columns if 'return_' in col]
        
        # Drop rows with NaN in return columns
        if return_cols:
            clean_df = clean_df.dropna(subset=return_cols)
        
        # Fill NaN in other columns with appropriate values
        # Fill numeric columns with 0
        numeric_cols = clean_df.select_dtypes(include=np.number).columns
        clean_df[numeric_cols] = clean_df[numeric_cols].fillna(0)
        
        return clean_df
    except Exception as e:
        logger.error(f"Error cleaning dataframe: {str(e)}")
        # Return the original dataframe if cleaning fails
        return df

def save_feature_matrix(df, date, output_dir, symbol, chunk=None):
    """Save the feature matrix as a parquet file"""
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        suffix = f"_{chunk}" if chunk else ""
        out_file = f"{output_dir}/features_{symbol}_{date}{suffix}.parquet"
        
        df.to_parquet(out_file, index=False)
        logger.info(f"Feature matrix saved to {out_file}")
        
        # Log a summary of the features
        feature_count = len(df.columns)
        row_count = len(df)
        logger.info(f"Feature matrix has {feature_count} features and {row_count} rows")
        
        return out_file
    except Exception as e:
        logger.error(f"Error saving feature matrix: {str(e)}")
        return None

def process_date(date, args, log_dir, output_dir, symbol, exchanges, trade_exchanges):
    """Process all data for a specific date"""
    logger.info(f"\n[PROCESSING] {date}")
    
    try:
        # Load order book data for all exchanges
        all_obs = {ex: load_orderbook(ex, date, log_dir, symbol) for ex in exchanges}
        all_obs = {k: v for k, v in all_obs.items() if v is not None}
        
        if len(all_obs) < 1:
            logger.error(f"No orderbook data available for {date}. Skipping.")
            return
        
        # Load trade flow data
        trade_flows = {ex: load_trade_flow(ex, date, log_dir, symbol) for ex in trade_exchanges}
        trade_flows = {k: v for k, v in trade_flows.items() if v is not None}
        
        # Load funding data
        funding_data = {ex: load_funding(ex, date, log_dir, symbol) for ex in trade_exchanges}
        funding_data = {k: v for k, v in funding_data.items() if v is not None}
        
        # Load cross-exchange data
        cross_ex_data = load_cross_exchange(date, log_dir, symbol)
        
        # Get base dataframe (use first exchange's orderbook as base)
        base_exchange = list(all_obs.keys())[0]
        base_df = all_obs[base_exchange]
        
        # Get start and end times
        start_time = base_df["timestamp"].min()
        end_time = base_df["timestamp"].max()
        
        # Process in chunks if requested
        if args.chunk > 0:
            chunks = pd.date_range(start=start_time, end=end_time, periods=args.chunk + 1)
            
            for i in range(args.chunk):
                chunk_start, chunk_end = chunks[i], chunks[i + 1]
                logger.info(f"Processing chunk {i+1}/{args.chunk}: {chunk_start} to {chunk_end}")
                
                # Slice orderbook data for this chunk
                chunk_obs = {}
                for ex, ob in all_obs.items():
                    chunk_ob = ob[(ob["timestamp"] >= chunk_start) & (ob["timestamp"] < chunk_end)].copy()
                    if not chunk_ob.empty:
                        chunk_obs[ex] = chunk_ob
                
                if len(chunk_obs) < 1:
                    logger.warning(f"No data in chunk {i+1}. Skipping.")
                    continue
                
                # Process the chunk
                base_exchange = list(chunk_obs.keys())[0]
                chunk_base_df = chunk_obs[base_exchange]
                
                # Build feature matrix
                merged = process_chunk(
                    chunk_base_df, 
                    chunk_obs, 
                    trade_flows, 
                    funding_data, 
                    cross_ex_data,
                    chunk_start,
                    chunk_end
                )
                
                if merged is not None and not merged.empty:
                    # Save the chunk
                    save_feature_matrix(merged, date, output_dir, symbol, chunk=f"chunk{i+1}")
        else:
            # Process the entire day
            merged = process_chunk(
                base_df, 
                all_obs, 
                trade_flows, 
                funding_data, 
                cross_ex_data,
                start_time,
                end_time
            )
            
            if merged is not None and not merged.empty:
                # Save the full day
                save_feature_matrix(merged, date, output_dir, symbol)
    except Exception as e:
        logger.error(f"Error processing date {date}: {str(e)}")

def process_chunk(base_df, orderbooks, trade_flows, funding_data, cross_ex_data, start_time, end_time):
    """Process a chunk of data to create a feature matrix"""
    try:
        # Merge orderbooks from different exchanges
        logger.info("Merging orderbook data...")
        merged = merge_orderbooks(base_df, orderbooks)
        
        # Merge trade flow data
        if trade_flows:
            logger.info("Merging trade flow data...")
            # Filter trade flow data to the chunk time range
            chunk_trade_flows = {}
            for ex, tf in trade_flows.items():
                if tf is not None:
                    chunk_tf = tf[(tf["timestamp"] >= start_time) & (tf["timestamp"] <= end_time)].copy()
                    if not chunk_tf.empty:
                        chunk_trade_flows[ex] = chunk_tf
            
            merged = merge_trade_flow(merged, chunk_trade_flows)
        
        # Merge funding data
        if funding_data:
            logger.info("Merging funding data...")
            merged = merge_funding(merged, funding_data)
        
        # Merge cross-exchange data
        if cross_ex_data is not None:
            logger.info("Merging cross-exchange data...")
            # Filter cross-exchange data to the chunk time range
            chunk_cross_ex = cross_ex_data[(cross_ex_data["timestamp"] >= start_time) & 
                                         (cross_ex_data["timestamp"] <= end_time)].copy()
            
            if not chunk_cross_ex.empty:
                merged = merge_cross_exchange(merged, chunk_cross_ex)
        
        # Add return and market activity features after combining all market data
        logger.info("Adding step-based return features...")
        merged = add_return_features(merged)
        
        logger.info("Adding past step-based momentum features...")
        merged = add_past_returns(merged)
        
        logger.info("Adding time-based forward return features...")
        merged = add_time_based_forward_returns(merged)
        
        logger.info("Adding microstructure delta features...")
        merged = add_micro_deltas(merged)
        
        logger.info("Adding refresh-rate features...")
        merged = add_refresh_rate(merged)
        
        # Clean the dataframe
        logger.info("Cleaning and finalizing feature matrix...")
        merged = clean_dataframe(merged)
        
        if merged.empty:
            logger.warning("No data left after cleaning. Skipping this chunk.")
            return None
        
        # Log column names
        logger.info(f"Feature matrix contains the following columns:")
        for col in sorted(merged.columns):
            logger.info(f"  - {col}")
        
        return merged
    except Exception as e:
        logger.error(f"Error processing chunk: {str(e)}")
        return None

def main():
    try:
        parser = argparse.ArgumentParser(description="Enhanced feature matrix builder for ML models")
        parser.add_argument("--date", type=str, help="Date in YYYY-MM-DD format")
        parser.add_argument("--all", action="store_true", help="Process all available dates")
        parser.add_argument("--chunk", type=int, default=0, help="Split into N chunks (e.g. 6 for 4-hour chunks)")
        parser.add_argument("--log_dir", type=str, default=DEFAULT_LOG_DIR, help="Directory containing log files")
        parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory to save feature matrices")
        parser.add_argument("--symbol", type=str, default=DEFAULT_SYMBOL, help="Trading symbol")
        
        args = parser.parse_args()
        
        # Use local variables instead of globals
        log_dir = args.log_dir
        output_dir = args.output_dir
        symbol = args.symbol
        exchanges = DEFAULT_EXCHANGES
        trade_exchanges = DEFAULT_TRADE_EXCHANGES
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get dates to process
        if args.all:
            dates = list_available_dates(log_dir, symbol, exchanges)
            logger.info(f"Found {len(dates)} available dates")
            # Start May
            start_date = "2025-05-03"
            dates = [d for d in dates if d >= start_date]
            logger.info(f"Filtered to {len(dates)} dates >= {start_date}")
        else:
            date_str = args.date or datetime.now().strftime("%Y-%m-%d")
            dates = [date_str]
        
        # Process each date
        for date in dates:
            process_date(date, args, log_dir, output_dir, symbol, exchanges, trade_exchanges)
        
        logger.info("Feature matrix generation completed!")
    except Exception as e:
        logger.error(f"Error in main function: {str(e)}")

if __name__ == "__main__":
    main()
