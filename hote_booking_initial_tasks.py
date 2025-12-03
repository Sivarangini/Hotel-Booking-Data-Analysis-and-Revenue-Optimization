import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import calendar
from statsmodels.tsa.seasonal import seasonal_decompose
from pandas.plotting import autocorrelation_plot
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, accuracy_score
from datetime import datetime

# Load the dataset
hotel_bookings = pd.read_csv('hotel_bookings.csv')

# 1. Remove duplicate rows
hotel_bookings.drop_duplicates(inplace=True)

# 2. Handle missing values
hotel_bookings['children'].fillna(0, inplace=True)
hotel_bookings['country'].fillna('Unknown', inplace=True)
hotel_bookings['agent'].fillna(0, inplace=True)
hotel_bookings['company'].fillna(0, inplace=True)

# 3. Correct data types
hotel_bookings['children'] = hotel_bookings['children'].astype(int)
hotel_bookings['agent']    = hotel_bookings['agent'].astype(int)
hotel_bookings['company']  = hotel_bookings['company'].astype(int)
hotel_bookings['reservation_status_date'] = pd.to_datetime(
    hotel_bookings['reservation_status_date'], errors='coerce'
)

#   - Convert text/object columns to categorical for efficiency
categorical_cols = [
    'hotel', 'arrival_date_month', 'meal', 'country',
    'market_segment', 'distribution_channel', 'reserved_room_type',
    'assigned_room_type', 'deposit_type', 'customer_type', 'reservation_status'
]
for col in categorical_cols:
    hotel_bookings[col] = hotel_bookings[col].astype('category')

# 4. Verify cleaning steps
print("Shape after cleaning:", hotel_bookings.shape)
print(hotel_bookings.info())
print(hotel_bookings.head())

# 5. Save the cleaned DataFrame
hotel_bookings.to_csv('hotel_bookings_cleaned.csv', index=False)
print("Cleaned data saved to 'hotel_bookings_cleaned.csv'")

# 6. Generate summary statistics
#   - Numerical variables
numeric_summary = hotel_bookings.describe().transpose()
print("\nNumerical Summary statistics:\n", numeric_summary)
#   - Categorical variables
categorical_summary = hotel_bookings[categorical_cols].describe().transpose()
print("\nCategorical Summary statistics:\n", categorical_summary)

# 7. Save summaries for further review
numeric_summary.to_csv('numerical_summary.csv')
categorical_summary.to_csv('categorical_summary.csv')
print("\nSummary statistics saved to 'numerical_summary.csv' and 'categorical_summary.csv'")

# 8. Visualizations
# 8.1 Distribution of numerical variables
numeric_cols = hotel_bookings.select_dtypes(include=[np.number]).columns.tolist()

# Histograms
hotel_bookings[numeric_cols].hist(bins=15, figsize=(15, 10))
plt.suptitle('Histogram of Numerical Variables')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('numeric_histograms.png')
plt.show()
plt.close()

# Boxplots
plt.figure(figsize=(12, len(numeric_cols) * 2))
hotel_bookings[numeric_cols].plot(kind='box', subplots=True, layout=(len(numeric_cols), 1), figsize=(8, len(numeric_cols) * 3))
plt.suptitle('Boxplots of Numerical Variables')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('numeric_boxplots.png')
plt.show()
plt.close()

# 8.2 Distribution of categorical variables
def plot_top_categories(df, cols, top_n=10):
    for col in cols:
        plt.figure(figsize=(10, 4))
        df[col].value_counts().nlargest(top_n).plot(kind='bar')
        plt.title(f'Top {top_n} categories in {col}')
        plt.xlabel(col)
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{col}_countplot.png')
        plt.show()
        plt.close()

plot_top_categories(hotel_bookings, categorical_cols)

# 8.3 Correlation heatmap for numerical variables
plt.figure(figsize=(12, 10))
corr = hotel_bookings[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()
plt.close()
# ─── 9. Time Series Analysis ────────────────────────────────────────────────────

# 9.1 Prepare time series index
# Ensure your date column is datetime and set as index
ts = hotel_bookings.set_index('reservation_status_date').sort_index()

# 9.2 Daily bookings count
daily_bookings = ts.resample('D').size()
plt.figure(figsize=(15, 4))
daily_bookings.plot()
plt.title('Daily Number of Bookings')
plt.xlabel('Date')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('ts_daily_bookings.png')
plt.show()
plt.close()

# 9.3 7-day rolling average to smooth noise
rolling_window = 7
daily_rolling = daily_bookings.rolling(window=rolling_window, center=True).mean()
plt.figure(figsize=(15, 4))
daily_bookings.plot(alpha=0.3, label='Daily')
daily_rolling.plot(color='orange', label=f'{rolling_window}-day MA')
plt.title('Daily Bookings with 7-Day Moving Average')
plt.xlabel('Date')
plt.ylabel('Count')
plt.legend()
plt.tight_layout()
plt.savefig('ts_daily_bookings_rolling.png')
plt.show()
plt.close()

# 9.4 Seasonal decomposition (additive model, yearly seasonality)
decomp = seasonal_decompose(daily_bookings, model='additive', period=365)
fig = decomp.plot()
fig.set_size_inches(12, 8)
plt.tight_layout()
plt.savefig('ts_decomposition.png')
plt.show()
plt.close()

# 9.5 Monthly average ADR (Average Daily Rate) over time
adr_monthly = ts['adr'].resample('M').mean()
plt.figure(figsize=(15, 4))
adr_monthly.plot(marker='o')
plt.title('Monthly Average Daily Rate (ADR)')
plt.xlabel('Month')
plt.ylabel('ADR')
plt.tight_layout()
plt.savefig('ts_monthly_adr.png')
plt.show()
plt.close()

# 9.6 Autocorrelation of daily bookings
plt.figure(figsize=(8, 4))
autocorrelation_plot(daily_bookings)
plt.title('Autocorrelation of Daily Bookings')
plt.tight_layout()
plt.savefig('ts_autocorrelation.png')
plt.show()
plt.close()

# 9.7 Heatmap: Bookings by Year vs Month
monthly_counts = ts.resample('M').size().to_frame('count')
monthly_counts['year'] = monthly_counts.index.year
monthly_counts['month'] = monthly_counts.index.month
pivot = monthly_counts.pivot_table(
    index='year', columns='month', values='count'
).reindex(columns=range(1,13))
plt.figure(figsize=(12, 6))
sns.heatmap(
    pivot,
    annot=True,
    fmt='g',
    cmap='YlGnBu',
    xticklabels=[calendar.month_abbr[m] for m in pivot.columns]
)
plt.title('Monthly Booking Counts Heatmap')
plt.xlabel('Month')
plt.ylabel('Year')
plt.tight_layout()
plt.savefig('ts_monthly_heatmap.png')
plt.show()
plt.close()

# 9.8 Weekday pattern: average bookings by day of week
weekday_counts = ts.groupby(ts.index.day_name()).size()
# Reorder days
order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
weekday_counts = weekday_counts.reindex(order)
plt.figure(figsize=(8, 4))
sns.barplot(x=weekday_counts.index, y=weekday_counts.values)
plt.title('Average Daily Bookings by Weekday')
plt.xlabel('Day of Week')
plt.ylabel('Bookings Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('ts_weekday_pattern.png')
plt.show()
plt.close()
# ────────────────────────────────────────────────────────────────────────────────
# ─── 10. Segment Analysis ───────────────────────────────────────────────────────

# 10.1 Categorical Segments
cat_segs = ['market_segment', 'distribution_channel', 'customer_type', 'deposit_type']

for seg in cat_segs:
    # Aggregate metrics
    seg_stats = (hotel_bookings
        .groupby(seg)
        .agg(
            Count=('hotel', 'count'),
            Cancel_Rate=('is_canceled', 'mean'),
            Avg_ADR=('adr', 'mean'),
            Avg_Lead_Time=('lead_time', 'mean'),
            Avg_Stays=('stays_in_weekend_nights', 'mean')
        )
        .sort_values('Count', ascending=False)
    )
    print(f"\nSegment stats for {seg}:\n", seg_stats, "\n")

    # Bar plot: Count by segment
    plt.figure(figsize=(8, 4))
    sns.barplot(
        x=seg_stats['Count'].values,
        y=seg_stats.index,
        palette='viridis'
    )
    plt.title(f'Bookings by {seg.replace("_"," ").title()}')
    plt.xlabel('Number of Bookings')
    plt.ylabel(seg.replace('_',' ').title())
    plt.tight_layout()
    plt.savefig(f'segment_{seg}_count.png')
    plt.show()
    plt.close()
# ────────────────────────────────────────────────────────────────────────────────
# ─── 11. Booking and Cancellation Analysis ────────────────────────────────────
# 11.1 Overall cancellation rate
cancel_counts = hotel_bookings['is_canceled'].value_counts().sort_index()
plt.figure(figsize=(6,4))
sns.barplot(x=cancel_counts.index, y=cancel_counts.values, palette='pastel')
plt.xticks([0,1], ['Not Canceled','Canceled'])
plt.title('Overall Cancellation Counts')
plt.ylabel('Number of Bookings')
plt.tight_layout()
plt.savefig('cancel_overall_counts.png')
plt.show()
plt.close()

# 11.2 ADR distribution by cancellation status
plt.figure(figsize=(8,4))
sns.boxplot(x='is_canceled', y='adr', data=hotel_bookings, showfliers=False)
plt.xticks([0,1], ['Not Canceled','Canceled'])
plt.title('ADR Distribution by Cancellation Status')
plt.ylabel('Average Daily Rate (ADR)')
plt.tight_layout()
plt.savefig('adr_by_cancellation.png')
plt.show()
plt.close()

# 11.3 Cancellation rate vs. lead time bins
bins = [0, 30, 60, 90, 120, 180, 365, hotel_bookings['lead_time'].max()]
labels = ['0–30','31–60','61–90','91–120','121–180','181–365','>365']
hotel_bookings['lead_time_bin'] = pd.cut(hotel_bookings['lead_time'], bins=bins, labels=labels, include_lowest=True)
lead_cancel_rate = hotel_bookings.groupby('lead_time_bin')['is_canceled'].mean()
plt.figure(figsize=(8,4))
sns.lineplot(x=lead_cancel_rate.index, y=lead_cancel_rate.values, marker='o')
plt.xticks(rotation=45)
plt.title('Cancellation Rate by Lead Time Bin')
plt.ylabel('Cancellation Rate')
plt.xlabel('Lead Time (days)')
plt.tight_layout()
plt.savefig('cancel_rate_leadtime.png')
plt.show()
plt.close()

# 11.4 Cancellation rate by key categorical attributes
for col in ['market_segment', 'deposit_type', 'customer_type', 'reserved_room_type']:
    rate = hotel_bookings.groupby(col)['is_canceled'].mean().sort_values(ascending=False)
    plt.figure(figsize=(8,4))
    sns.barplot(x=rate.values, y=rate.index, palette='mako')
    plt.title(f'Cancellation Rate by {col.replace("_"," ").title()}')
    plt.xlabel('Cancellation Rate')
    plt.ylabel(col.replace('_',' ').title())
    plt.tight_layout()
    plt.savefig(f'cancel_rate_{col}.png')
    plt.show()
    plt.close()

# 11.5 Correlation heatmap: numeric features vs. cancellation
num_feats = [
    'lead_time', 'adr', 'stays_in_weekend_nights', 'stays_in_week_nights',
    'adults', 'children', 'babies', 'total_of_special_requests',
    'previous_cancellations', 'previous_bookings_not_canceled',
    'booking_changes', 'days_in_waiting_list'
]
corr = hotel_bookings[num_feats + ['is_canceled']].corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Matrix (including Cancellation)')
plt.tight_layout()
plt.savefig('corr_cancellation.png')
plt.show()
plt.close()

# 11.6 Simple logistic regression: which factors drive cancellations?
X = hotel_bookings[num_feats].fillna(0)
y = hotel_bookings['is_canceled']

# scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# fit model
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

# predictions & metrics
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:,1]
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.2f}")
plt.plot([0,1],[0,1],'--', alpha=0.7)
plt.title('ROC Curve for Cancellation Model')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('cancellation_roc_curve.png')
plt.show()
plt.close()

# Clean up
hotel_bookings.drop(columns=['lead_time_bin'], inplace=True)
# ────────────────────────────────────────────────────────────────────────────────
# ─── 12. Actionable Insights ────────────────────────────────────────────────

def generate_actionable_insights(df):
    insights = []

    # 12.1 High‐risk segments by cancellation
    seg_cancel = df.groupby('market_segment')['is_canceled'].mean().sort_values(ascending=False)
    worst_seg = seg_cancel.index[0]
    worst_rate = seg_cancel.iloc[0]
    insights.append(
        f"Market segment '{worst_seg}' has the highest cancellation rate ({worst_rate:.1%}). "
        "Consider offering targeted flexible‐cancellation options or small incentives (e.g. free breakfast) "
        "to bookings in this segment to reduce churn."
    )

    # 12.2 Off‐peak months for occupancy boosting
    monthly_counts = df.resample('M', on='reservation_status_date').size()
    off_peak = monthly_counts.sort_values().index[:2]
    off_peak_names = ", ".join([m.strftime("%B") for m in off_peak])
    insights.append(
        f"Booking volumes are lowest in {off_peak_names}. Plan promotional campaigns (e.g. discounted weekend packages) "
        "during these months to drive demand."
    )

    # 12.3 Weekday low‐traffic days
    weekday_counts = df.groupby(df['reservation_status_date'].dt.day_name()).size()
    low_day = weekday_counts.sort_values().index[0]
    insights.append(
        f"{low_day}s have the fewest bookings on average. Introduce weekday‐only perks (e.g. spa credits on {low_day}s) "
        "to attract midweek guests."
    )

    # 12.4 Peak ADR period upsell opportunities
    adr_monthly = df.resample('M', on='reservation_status_date')['adr'].mean()
    best_adr_month = adr_monthly.sort_values(ascending=False).index[0]
    insights.append(
        f"The highest average ADR occurs in {best_adr_month.strftime('%B')}. Leverage this high‐demand period "
        "by offering premium room upsells and F&B packages."
    )

    # 12.5 Cluster‐based segment recommendations
    if 'Cluster' in df.columns:
        # Compute cancellation by cluster
        cluster_cancel = df.groupby('Cluster')['is_canceled'].mean()
        high_cancel_cluster = cluster_cancel.idxmax()
        high_cancel_rate = cluster_cancel.max()
        insights.append(
            f"Cluster {high_cancel_cluster} shows the highest cancellation rate ({high_cancel_rate:.1%}). "
            "Review this group's booking patterns and consider proactive outreach or adjusted deposit policies."
        )
        # Profile: average lead_time
        features = [
            'lead_time', 'adr', 'stays_in_weekend_nights',
            'previous_cancellations', 'total_of_special_requests'
        ]
        profile = df.groupby('Cluster')[features].mean().round(1)
        avg_lead = profile.loc[high_cancel_cluster, 'lead_time']
        insights.append(
            f"Bookings in Cluster {high_cancel_cluster} have an average lead time of {avg_lead} days. "
            "You might send reminder emails or special offers closer to arrival to decrease cancellation risk."
        )

    return insights

# Generate and display
actionable = generate_actionable_insights(hotel_bookings)
print("\nActionable Insights:")
for insight in actionable:
    print("•", insight)
# ────────────────────────────────────────────────────────────────────────────────


