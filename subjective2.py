import pandas as pd

# 1. Load data from your local path
df = pd.read_csv(
    r"C:\Users\ADMIN\OneDrive\Desktop\Rangini\Projects Rangini\Python\hotel_bookings_cleaned.csv"
)

# 2. Create a numeric cancellation flag
if 'is_canceled' in df.columns:
    df['canceled_flag'] = df['is_canceled']
else:
    df['canceled_flag'] = (
        df['cancellation_status']
        .str.strip().str.lower()
        .map({'not canceled': 0, 'canceled': 1, 'cancelled': 1})
    )

# 3. Clean and split by special‐requests presence
df_clean = df.dropna(subset=['total_of_special_requests', 'canceled_flag'])
with_req    = df_clean[df_clean['total_of_special_requests'] > 0]
without_req = df_clean[df_clean['total_of_special_requests'] == 0]

# 4. Compute cancellation rates
rate_with    = with_req['canceled_flag'].mean() * 100
rate_without = without_req['canceled_flag'].mean() * 100

# 5. Compute average requests by cancellation status
avg_req_canceled     = df_clean[df_clean['canceled_flag'] == 1]['total_of_special_requests'].mean()
avg_req_not_canceled = df_clean[df_clean['canceled_flag'] == 0]['total_of_special_requests'].mean()

# 6. Compute Pearson correlation
corr = df_clean['total_of_special_requests'].corr(df_clean['canceled_flag'])

print(f"Cancellation rate (with requests):    {rate_with:.2f}%")
print(f"Cancellation rate (no requests):      {rate_without:.2f}%\n")

print(f"Avg. requests (canceled bookings):    {avg_req_canceled:.2f}")
print(f"Avg. requests (non-canceled bookings): {avg_req_not_canceled:.2f}\n")

print(f"Pearson corr. (requests vs. canceled): {corr:.3f}")
