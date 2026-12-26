import io
import time
import pandas as pd
import requests
import yfinance as yf
from google.cloud import bigquery

PROJECT_ID = "yfinancedata1mnt"
DATASET_ID = "trading_brain"
TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.rolling_7day_1min"

MIN_AVG_VOLUME = 500000      # 5 Lakhs
YF_BATCH_SIZE = 25           # Tickers per yfinance request
YF_PAUSE_SECONDS = 2         # Pause between yfinance batches
BQ_UPLOAD_ROW_BATCH = 50000  # Rows per BigQuery upload job

client = bigquery.Client(project=PROJECT_ID)


def get_all_nse_symbols():
    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        df_symbols = pd.read_csv(io.StringIO(response.text))
        df_symbols.columns = df_symbols.columns.str.strip()
        if "SERIES" in df_symbols.columns:
            df_symbols = df_symbols[df_symbols["SERIES"].str.strip() == "EQ"]
        symbols = (
            df_symbols["SYMBOL"].dropna().astype(str).str.strip() + ".NS"
        ).tolist()
        print(f"Fetched {len(symbols)} EQ symbols from NSE.")
        return symbols
    except Exception as e:
        print(f"Failed to fetch symbols from NSE: {e}")
        return []


def cleanup_old_data():
    """Removes records older than 7 days to maintain a rolling window."""
    delete_query = f"""
    DELETE FROM `{TABLE_ID}`
    WHERE timestamp < TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY)
    """
    try:
        print("Cleaning up data older than 7 days...")
        query_job = client.query(delete_query)
        query_job.result()
        print("Old data cleanup complete.")
    except Exception as e:
        print(f"Error during cleanup (skipping if table is new/empty): {e}")


def download_batch_with_retry(batch, period, interval, retries=(0, 30, 60)):
    for wait in retries:
        if wait > 0:
            print(f"  Rate limit or empty response. Sleeping {wait}s...")
            time.sleep(wait)
        try:
            df = yf.download(
                batch,
                period=period,
                interval=interval,
                threads=False,
                progress=False,
            )
            if not df.empty:
                return df
        except Exception as e:
            print(f"  Error fetching batch: {e}")
    return pd.DataFrame()


def get_eligible_tickers(symbols, min_vol=MIN_AVG_VOLUME):
    eligible = []
    total_batches = (len(symbols) + YF_BATCH_SIZE - 1) // YF_BATCH_SIZE
    print(f"Screening {len(symbols)} stocks in {total_batches} batches...")

    for idx in range(0, len(symbols), YF_BATCH_SIZE):
        batch = symbols[idx : idx + YF_BATCH_SIZE]
        batch_num = (idx // YF_BATCH_SIZE) + 1
        df_daily = download_batch_with_retry(batch, period="10d", interval="1d")
        if not df_daily.empty:
            for symbol in batch:
                try:
                    if isinstance(df_daily.columns, pd.MultiIndex):
                        sub = df_daily.xs(
                            symbol, level=1, axis=1, drop_level=True
                        )
                    else:
                        sub = df_daily

                    if "Volume" in sub.columns:
                        avg_vol = sub["Volume"].dropna().tail(5).mean()
                        if pd.notna(avg_vol) and avg_vol >= min_vol:
                            eligible.append(symbol)
                except KeyError:
                    continue
        print(
            f"  Screening batch {batch_num}/{total_batches} done. "
            f"Eligible: {len(eligible)}"
        )
        time.sleep(YF_PAUSE_SECONDS)

    print(f"Screening complete. {len(eligible)} stocks passed.")
    return eligible


def upload_to_bigquery(frames, job_config):
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    job = client.load_table_from_dataframe(
        combined, TABLE_ID, job_config=job_config
    )
    job.result()
    print(f"  Uploaded {len(combined):,} rows to BigQuery.")


def fetch_and_upload():
    all_symbols = get_all_nse_symbols()
    if not all_symbols:
        return

    eligible_symbols = get_eligible_tickers(all_symbols)
    if not eligible_symbols:
        print("No stocks met the volume criteria.")
        return

    # Purge data older than 7 days before appending new rows
    cleanup_old_data()

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND
    )

    buffer_frames = []
    buffered_rows = 0
    total_batches = (len(eligible_symbols) + YF_BATCH_SIZE - 1) // YF_BATCH_SIZE

    for idx in range(0, len(eligible_symbols), YF_BATCH_SIZE):
        batch = eligible_symbols[idx : idx + YF_BATCH_SIZE]
        batch_num = (idx // YF_BATCH_SIZE) + 1
        df_1m = download_batch_with_retry(batch, period="1d", interval="1m")
        if not df_1m.empty:
            for symbol in batch:
                try:
                    if isinstance(df_1m.columns, pd.MultiIndex):
                        sub = df_1m.xs(
                            symbol, level=1, axis=1, drop_level=True
                        )
                    else:
                        sub = df_1m

                    sub = sub.dropna(how="all").reset_index(drop=False)
                    if sub.empty:
                        continue
                    sub = sub.rename(
                        columns={
                            "Datetime": "timestamp",
                            "Date": "timestamp",
                            "Open": "open",
                            "High": "high",
                            "Low": "low",
                            "Close": "close",
                            "Volume": "volume",
                        }
                    )
                    sub["symbol"] = symbol
                    sub = sub[
                        [
                            "timestamp",
                            "symbol",
                            "open",
                            "high",
                            "low",
                            "close",
                            "volume",
                        ]
                    ]
                    buffer_frames.append(sub)
                    buffered_rows += len(sub)
                except KeyError:
                    continue

        print(
            f"  1m batch {batch_num}/{total_batches} fetched. "
            f"Buffered: {buffered_rows:,}"
        )

        if buffered_rows >= BQ_UPLOAD_ROW_BATCH:
            upload_to_bigquery(buffer_frames, job_config)
            buffer_frames = []
            buffered_rows = 0
            time.sleep(2)

        time.sleep(YF_PAUSE_SECONDS)

    if buffer_frames:
        upload_to_bigquery(buffer_frames, job_config)


if __name__ == "__main__":
    fetch_and_upload()
