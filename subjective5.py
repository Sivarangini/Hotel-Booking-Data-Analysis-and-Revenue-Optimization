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

# 3. Total nights stayed
df['total_stay_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']

# 4. Split domestic vs. international
domestic = df[df['country'] == 'PRT']
international = df[df['country'] != 'PRT']

# 5. Identify top 5 international countries
top_countries = (
    international['country']
    .value_counts()
    .head(5)
    .index
    .tolist()
)

# 6. Helper to compute metrics
def compute_metrics(sub_df):
    return {
        'bookings': len(sub_df),
        'pct_bookings': 100 * len(sub_df) / len(df),
        'avg_lead_time': sub_df['lead_time'].mean(),
        'cancellation_rate': 100 * sub_df['canceled_flag'].mean(),
        'avg_adr': sub_df['adr'].mean(),
        'avg_stay': sub_df['total_stay_nights'].mean()
    }

# 7. Gather metrics
results = {'Domestic (PRT)': compute_metrics(domestic)}
for c in top_countries:
    results[c] = compute_metrics(international[international['country'] == c])

# 8. Format as DataFrame
metrics_df = (
    pd.DataFrame(results)
    .T
    .round(2)
    .assign(
        pct_bookings=lambda d: d['pct_bookings'].round(2),
        cancellation_rate=lambda d: d['cancellation_rate'].round(2),
        avg_lead_time=lambda d: d['avg_lead_time'].round(2),
        avg_adr=lambda d: d['avg_adr'].round(2),
        avg_stay=lambda d: d['avg_stay'].round(2)
    )
)

print(metrics_df)
