import pandas as pd

# 1. Load data
df = pd.read_csv(
    r"C:\Users\ADMIN\OneDrive\Desktop\Rangini\Projects Rangini\Python\hotel_bookings_cleaned.csv"
)

# 2. Normalize cancellation flag
if 'is_canceled' in df.columns:
    df['canceled_flag'] = df['is_canceled']
else:
    df['canceled_flag'] = (
        df['cancellation_status']
        .str.strip().str.lower()
        .map({'not canceled': 0, 'canceled': 1, 'cancelled': 1})
    )

# 3. Build a proper datetime for arrival day
df['arrival_date'] = pd.to_datetime(
    df['arrival_date_year'].astype(str) + '-' +
    df['arrival_date_month'] + '-' +
    df['arrival_date_day_of_month'].astype(str),
    format='%Y-%B-%d'
)
df['day_of_week'] = df['arrival_date'].dt.day_name()

# 4. Compute cancellation rate by day of week
stats = (
    df
    .groupby('day_of_week')
    .agg(
        bookings=('canceled_flag', 'size'),
        cancellation_rate=('canceled_flag', lambda x: 100 * x.mean())
    )
    .round(2)
)

# 5. Reorder and display
order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
stats = stats.reindex(order)
print(stats)
