import pandas as pd

# 1. Load data from your local path
df = pd.read_csv(
    r"C:\Users\ADMIN\OneDrive\Desktop\Rangini\Projects Rangini\Python\hotel_bookings_cleaned.csv"
)

# 2. Create a numeric cancellation flag
if 'is_canceled' in df.columns:
    df['is_canceled_flag'] = df['is_canceled']
else:
    df['is_canceled_flag'] = (
        df['cancellation_status']
        .str.strip().str.lower()
        .map({'not canceled': 0, 'canceled': 1, 'cancelled': 1})
    )

# 3. Compute Pearson correlation between lead_time and cancellation
corr = df['lead_time'].corr(df['is_canceled_flag'])
print(f"Pearson correlation (lead_time vs. cancellation): {corr:.3f}")

# 4. Define lead_time bins
max_lt = df['lead_time'].max()
bins = [-1, 7, 30, 90, 180, max_lt]
labels = ['<=7 days', '8-30 days', '31-90 days', '91-180 days', '>180 days']
df['lead_time_bin'] = pd.cut(df['lead_time'], bins=bins, labels=labels)

# 5. Compute cancellation rate and counts per bin
summary = (
    df
    .groupby('lead_time_bin')
    .agg(
        total_bookings=('is_canceled_flag', 'size'),
        cancellation_rate=('is_canceled_flag', lambda x: 100 * x.mean())
    )
    .round(2)
)

print("\nCancellation rate by lead_time bucket:")
print(summary)
