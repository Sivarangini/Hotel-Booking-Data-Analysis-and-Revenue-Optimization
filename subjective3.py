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

# 3. Total length of stay
df['total_stay_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']

# 4. Classify origin
df['guest_origin'] = df['country'].apply(lambda x: 'Domestic' if x == 'PRT' else 'International')

# 5. Compute metrics by origin
metrics = df.groupby('guest_origin').agg(
    bookings=('guest_origin','size'),
    pct_bookings=('guest_origin', lambda x: 100 * len(x) / len(df)),
    avg_lead_time=('lead_time','mean'),
    cancellation_rate=('canceled_flag','mean'),
    avg_adr=('adr','mean'),
    avg_stay=('total_stay_nights','mean')
)

# 6. Round and format
metrics = metrics.assign(
    pct_bookings=lambda x: x['pct_bookings'].round(2),
    avg_lead_time=lambda x: x['avg_lead_time'].round(2),
    cancellation_rate=lambda x: (x['cancellation_rate']*100).round(2),
    avg_adr=lambda x: x['avg_adr'].round(2),
    avg_stay=lambda x: x['avg_stay'].round(2)
)

print(metrics)
