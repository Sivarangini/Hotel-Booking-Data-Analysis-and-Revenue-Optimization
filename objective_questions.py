import os
import pandas as pd
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# -----------------------------------------------
# Utility: load the CSV (with folder scan + file dialog)
# -----------------------------------------------
def load_csv(csv_name: str = "hotel_bookings_cleaned.csv") -> pd.DataFrame:
    cwd = os.getcwd()
    print(f"⮕ Current working directory: {cwd!r}")
    found = [f for f in os.listdir(cwd) if f.lower().endswith(".csv")]
    print("⮕ CSV files in this folder:", found)

    if csv_name in found:
        path = os.path.join(cwd, csv_name)
    else:
        print(f" '{csv_name}' not found in {cwd!r}. Please select it manually:")
        Tk().withdraw()
        path = askopenfilename(
            title=f"Select {csv_name}",
            filetypes=[("CSV files","*.csv")]
        )
        if not path:
            raise FileNotFoundError("No CSV file selected – aborting.")
        print(f"⮕ Loading from: {path!r}")

    return pd.read_csv(path)


# -----------------------------------------------
# Utility: compute average lead times by cancellation status
# -----------------------------------------------
def compute_avg_lead_times(df: pd.DataFrame) -> pd.Series:
    if 'is_canceled' in df.columns:
        df['status'] = df['is_canceled'].map({0: 'Not Canceled', 1: 'Canceled'})
    elif 'cancellation_status' in df.columns:
        df['status'] = (
            df['cancellation_status']
              .str.strip()
              .str.lower()
              .map({'not canceled': 'Not Canceled',
                    'canceled':     'Canceled',
                    'cancelled':    'Canceled'})
        )
    else:
        raise KeyError("No cancellation column ('is_canceled' or 'cancellation_status') found.")

    if 'lead_time' not in df.columns:
        raise KeyError("Column 'lead_time' not found in the data.")

    df_clean = df.dropna(subset=['status','lead_time'])
    return df_clean.groupby('status')['lead_time'].mean().round(2)


# -----------------------------------------------
# Utility: compute the month with the highest number of bookings
# -----------------------------------------------
def compute_top_booking_month(df: pd.DataFrame):
    if 'arrival_date_month' not in df.columns:
        raise KeyError("Column 'arrival_date_month' not found in the data.")
    counts = df['arrival_date_month'].value_counts()
    return counts.idxmax(), counts.max()


# -----------------------------------------------
# Utility: distribution of ADR across customer types
# -----------------------------------------------
def compute_adr_distribution(df: pd.DataFrame) -> pd.DataFrame:
    if 'adr' not in df.columns or 'customer_type' not in df.columns:
        raise KeyError("Required columns 'adr' and/or 'customer_type' not found.")
    df_clean = df.dropna(subset=['customer_type','adr'])
    return df_clean.groupby('customer_type')['adr'].describe().round(2)


# -----------------------------------------------
# Utility: compute special requests statistics
# -----------------------------------------------
def compute_special_requests_stats(df: pd.DataFrame):
    col = 'total_of_special_requests'
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in the data.")
    df_clean = df.dropna(subset=[col])
    num_with = (df_clean[col] > 0).sum()
    avg_per_booking = df_clean[col].mean().round(2)
    return num_with, avg_per_booking


# -----------------------------------------------
# Utility: compute cancellation rate by market segment
# -----------------------------------------------
def compute_cancellation_rate_by_segment(df: pd.DataFrame) -> pd.Series:
    if 'market_segment' not in df.columns:
        raise KeyError("Column 'market_segment' not found in the data.")
    if 'is_canceled' in df.columns:
        df['canceled_flag'] = df['is_canceled']
    else:
        df['canceled_flag'] = (
            df['cancellation_status']
              .str.strip()
              .str.lower()
              .map({'not canceled': 0, 'canceled': 1, 'cancelled': 1})
        )
    df_clean = df.dropna(subset=['market_segment','canceled_flag'])
    return df_clean.groupby('market_segment')['canceled_flag'].mean().mul(100).round(2)


# -----------------------------------------------
# Utility: compute distribution channel with highest average ADR
# -----------------------------------------------
def compute_top_adr_by_distribution_channel(df: pd.DataFrame):
    if 'distribution_channel' not in df.columns or 'adr' not in df.columns:
        raise KeyError("Required columns 'distribution_channel' and/or 'adr' not found.")
    df_clean = df.dropna(subset=['distribution_channel','adr'])
    means = df_clean.groupby('distribution_channel')['adr'].mean().round(2)
    return means.idxmax(), means.max()


# -----------------------------------------------
# Utility: compute correlation between lead time and length of stay
# -----------------------------------------------
def compute_lead_time_stay_correlation(df: pd.DataFrame):
    required = ['lead_time', 'stays_in_weekend_nights', 'stays_in_week_nights']
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in the data.")
    df_clean = df.dropna(subset=required)
    df_clean['total_stay_nights'] = (
        df_clean['stays_in_weekend_nights'] + df_clean['stays_in_week_nights']
    )
    return round(df_clean['lead_time'].corr(df_clean['total_stay_nights']), 3)


# -----------------------------------------------
# Utility: compute bookings including children and/or babies
# -----------------------------------------------
def compute_bookings_with_kids(df: pd.DataFrame):
    for col in ['children', 'babies']:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in the data.")
    df_clean = df.dropna(subset=['children', 'babies'])
    return df_clean[(df_clean['children'] > 0) | (df_clean['babies'] > 0)].shape[0]


# -----------------------------------------------
# Utility: compute average lead time by guest type
# -----------------------------------------------
def compute_avg_lead_time_by_guest_type(df: pd.DataFrame) -> pd.Series:
    if 'is_repeated_guest' not in df.columns:
        raise KeyError("Column 'is_repeated_guest' not found in the data.")
    if 'lead_time' not in df.columns:
        raise KeyError("Column 'lead_time' not found in the data.")
    df_clean = df.dropna(subset=['is_repeated_guest', 'lead_time'])
    df_clean['guest_type'] = df_clean['is_repeated_guest'].map({
        0: 'New Guest', 1: 'Repeated Guest'
    })
    return df_clean.groupby('guest_type')['lead_time'].mean().round(2)


# -----------------------------------------------
# Utility: compute most common reserved vs assigned room type combo
# -----------------------------------------------
def compute_top_room_type_combo(df: pd.DataFrame):
    if 'reserved_room_type' not in df.columns or 'assigned_room_type' not in df.columns:
        raise KeyError("Column 'reserved_room_type' or 'assigned_room_type' not found.")
    df_clean = df.dropna(subset=['reserved_room_type', 'assigned_room_type'])
    combo_counts = df_clean.groupby(['reserved_room_type', 'assigned_room_type']).size()
    top_combo = combo_counts.idxmax()
    count = combo_counts.max()
    return top_combo, count


def main():
    # Load the dataset
    df = load_csv()

    # ===============================================================================
    # Objective question 1: What is the average lead time for bookings that are canceled versus those that are not canceled?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 1: What is the average lead time for bookings that are canceled versus those that are not canceled?")
    print("="*80)
    for status, days in compute_avg_lead_times(df).items():
        print(f"• Average lead time for {status}: {days} days")

    # ===============================================================================
    # Objective question 2: Which month has the highest number of bookings?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 2: Which month has the highest number of bookings?")
    print("="*80)
    month, cnt = compute_top_booking_month(df)
    print(f"• {month} ({cnt} bookings)")

    # ===============================================================================
    # Objective question 3: What is the distribution of ADR across different customer types?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 3: What is the distribution of ADR across different customer types?")
    print("="*80)
    print(compute_adr_distribution(df))

    # ===============================================================================
    # Objective question 4: How many bookings had special requests, and what is the average number of special requests per booking?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 4: How many bookings had special requests, and what is the average number of special requests per booking?")
    print("="*80)
    num, avg = compute_special_requests_stats(df)
    print(f"• Number of bookings with special requests: {num}")
    print(f"• Average per booking: {avg}")

    # ===============================================================================
    # Objective question 5: What is the cancellation rate for each market segment?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 5: What is the cancellation rate for each market segment?")
    print("="*80)
    for seg, rate in compute_cancellation_rate_by_segment(df).items():
        print(f"• {seg}: {rate}% canceled")

    # ===============================================================================
    # Objective question 6: Which distribution channel has the highest average ADR?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 6: Which distribution channel has the highest average ADR?")
    print("="*80)
    channel, adr_val = compute_top_adr_by_distribution_channel(df)
    print(f"• {channel}: {adr_val} average ADR")

    # ===============================================================================
    # Objective question 7: What is the correlation between lead time and the length of stay?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 7: What is the correlation between lead time and the length of stay?")
    print("="*80)
    corr = compute_lead_time_stay_correlation(df)
    print(f"• Pearson correlation: {corr}")

    # ===============================================================================
    # Objective question 8: How many bookings include children and/or babies?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 8: How many bookings include children and/or babies?")
    print("="*80)
    kids_count = compute_bookings_with_kids(df)
    print(f"• Number of bookings with children and/or babies: {kids_count}")

    # ===============================================================================
    # Objective question 9: What is the average lead time for repeated guests compared to new guests?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 9: What is the average lead time for repeated guests compared to new guests?")
    print("="*80)
    for guest_type, days in compute_avg_lead_time_by_guest_type(df).items():
        print(f"• Average lead time for {guest_type}: {days} days")

    # ===============================================================================
    # Objective question 10: What is the most common combination of reserved room type and assigned room type?
    # ===============================================================================
    print("\n" + "="*80)
    print("Objective question 10: What is the most common combination of reserved room type and assigned room type?")
    print("="*80)
    combo, combo_count = compute_top_room_type_combo(df)
    print(f"• Most common combo — Reserved: {combo[0]}, Assigned: {combo[1]} ({combo_count} bookings)")

if __name__ == "__main__":
    main()
