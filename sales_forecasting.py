import pandas as pd
import streamlit as st
import plotly.express as px 
#read file

df = pd.read_excel(r"C:\Users\Lenovo\Desktop\Data Analysis\Batch_315\Walmart Data Analysis and Forcasting.xlsx")
print(df)

df.info()

print(df.isnull().any()) # Check for null values
print(df.isnull().sum().sum())  # check for total null values

df['Date'] = pd.to_datetime(df['Date']) # Date column is in datetime format
df.info()

for store in sorted(df['Store'].unique()):
    store_data = df[df['Store'] == store].sort_values('Date')

    expected = pd.date_range(
        start=store_data['Date'].min(),
        end=store_data['Date'].max(),
        freq='W-FRI'   # Walmart dataset is weekly on Fridays
    )

    missing = expected.difference(store_data['Date'])

    print(f"Store {store}: {len(missing)} missing weeks")
    if len(missing) > 0:
        print(missing)

expected_stores = set(range(1, 46)) # missing stores
actual_stores = set(df['Store'].unique())

missing_stores = expected_stores - actual_stores
print("missing stores:", missing_stores)


duplicates= df.duplicated().sum()
df[df.duplicated()]
print("Duplicate rows:", duplicates)
df.info()

# Missing values
df.isnull().sum()

# Duplicate rows
df.duplicated().sum()

# Number of unique stores
df['Store'].nunique()

# Number of unique weeks
df['Date'].nunique()

print("_________________________________________________________________________________")
print("_________________________________________________________________________________")

#Exploratory Data Analysis
print("Exploratory Data Analysis")
print("_________________________________________________________________________________")
print("_________________________________________________________________________________")
print()
print("Q) Which stores generate the highest sales?")
store_sales = df.groupby('Store')['Weekly_Sales'].sum()

ranked_sales = store_sales.sort_values(ascending=False)

print(ranked_sales)
print()
highest_store = store_sales.idxmax() #store with highest sale
highest_sales = store_sales.max()

print("Store with Highest Sales:", highest_store)
print("Total Sales of store",highest_store,"is:", highest_sales)

print()
lowest_store = store_sales.idxmin()#store with lowest sale
lowest_sales = store_sales.min()

print("Store with Lowest Sales:", lowest_store)
print("Total Sales of store",lowest_store,"is:", lowest_sales)

import streamlit as st
import pandas as pd
import plotly.express as px

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="Retail Sales Dashboard",
                   layout="wide")

st.title("🛒 Retail Sales Forecasting Dashboard")

# ---------------------------
# LOAD DATA
# ---------------------------



df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# Feature Engineering
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month_name()
df["Quarter"] = df["Date"].dt.quarter

# ---------------------------
# KPI CARDS
# ---------------------------

total_sales = df["Weekly_Sales"].sum()

avg_sales = df["Weekly_Sales"].mean()

best_store = (
    df.groupby("Store")["Weekly_Sales"]
      .sum()
      .idxmax()
)

worst_store = (
    df.groupby("Store")["Weekly_Sales"]
      .sum()
      .idxmin()
)

col1,col2,col3,col4 = st.columns(4)

col1.metric("Total Sales",
            f"${total_sales:,.0f}")

col2.metric("Average Weekly Sales",
            f"${avg_sales:,.0f}")

col3.metric("Best Store",
            best_store)

col4.metric("Worst Store",
            worst_store)

st.divider()

# ---------------------------
# SALES TREND
# ---------------------------

st.subheader("Weekly Sales Trend")

trend = (
    df.groupby("Date")["Weekly_Sales"]
      .sum()
      .reset_index()
)

fig = px.line(
    trend,
    x="Date",
    y="Weekly_Sales",
    markers=True
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------
# TOP STORES
# ---------------------------

st.subheader("Top Performing Stores")

store_sales = (
    df.groupby("Store")["Weekly_Sales"]
      .sum()
      .reset_index()
      .sort_values(by="Weekly_Sales",
                   ascending=False)
)

fig = px.bar(
    store_sales,
    x="Store",
    y="Weekly_Sales"
)

st.plotly_chart(fig,
                use_container_width=True)

# ---------------------------
# HOLIDAY SALES
# ---------------------------

st.subheader("Holiday vs Non-Holiday")

holiday = (
    df.groupby("Holiday_Flag")["Weekly_Sales"]
      .mean()
      .reset_index()
)

holiday["Holiday_Flag"] = holiday["Holiday_Flag"].map({
    0:"Non-Holiday",
    1:"Holiday"
})

fig = px.bar(
    holiday,
    x="Holiday_Flag",
    y="Weekly_Sales",
    color="Holiday_Flag"
)

st.plotly_chart(fig,
                use_container_width=True)

# ---------------------------
# MONTHLY SALES
# ---------------------------

st.subheader("Monthly Sales")

month_order = [
    "January","February","March","April",
    "May","June","July","August",
    "September","October","November","December"
]

monthly = (
    df.groupby("Month")["Weekly_Sales"]
      .sum()
      .reindex(month_order)
      .reset_index()
)

fig = px.bar(
    monthly,
    x="Month",
    y="Weekly_Sales"
)

st.plotly_chart(fig,
                use_container_width=True)

# ---------------------------
# CORRELATION HEATMAP
# ---------------------------

st.subheader("Correlation Heatmap")

corr = df[[
    "Weekly_Sales",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment"
]].corr()

fig = px.imshow(
    corr,
    text_auto=True,
    aspect="auto"
)

st.plotly_chart(fig,
                use_container_width=True)

# ---------------------------
# SCATTER PLOTS
# ---------------------------

col1,col2 = st.columns(2)

with col1:

    st.subheader("Temperature vs Sales")

    fig = px.scatter(
        df,
        x="Temperature",
        y="Weekly_Sales"
    )

    st.plotly_chart(fig,
                    use_container_width=True)

with col2:

    st.subheader("Fuel Price vs Sales")

    fig = px.scatter(
        df,
        x="Fuel_Price",
        y="Weekly_Sales"
    )

    st.plotly_chart(fig,
                    use_container_width=True)

# ---------------------------
# DATA TABLE
# ---------------------------

st.subheader("Dataset Preview")

st.dataframe(df.head())

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
import plotly.graph_objects as go
import numpy as np

# ==========================================================
# SALES FORECASTING
# ==========================================================

st.header("📈 Sales Forecasting")

# -------------------------
# Feature Engineering
# -------------------------

forecast_df = df.copy()

forecast_df["Year"] = forecast_df["Date"].dt.year
forecast_df["Month"] = forecast_df["Date"].dt.month
forecast_df["Week"] = (
    forecast_df["Date"]
    .dt.isocalendar()
    .week
    .astype(int)
)

forecast_df["Quarter"] = (
    forecast_df["Date"]
    .dt.quarter
)

# Previous week's sales

forecast_df["Lag_1"] = (
    forecast_df["Weekly_Sales"]
    .shift(1)
)

# Average of previous 4 weeks

forecast_df["Rolling_Mean_4"] = (
    forecast_df["Weekly_Sales"]
    .rolling(window=4)
    .mean()
)

forecast_df.dropna(inplace=True)

# -------------------------
# Features
# -------------------------

features = [
    "Store",
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Year",
    "Month",
    "Week",
    "Quarter",
    "Lag_1",
    "Rolling_Mean_4",
]

X = forecast_df[features]
y = forecast_df["Weekly_Sales"]

# -------------------------
# Train/Test Split
# -------------------------

split_index = int(len(forecast_df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# -------------------------
# Train Model
# -------------------------

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
)

model.fit(X_train, y_train)

# -------------------------
# Predictions
# -------------------------

predictions = model.predict(X_test)

# -------------------------
# Evaluation
# -------------------------

mae = mean_absolute_error(
    y_test,
    predictions,
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions,
    )
)

r2 = r2_score(
    y_test,
    predictions,
)

st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric(
    "MAE",
    f"{mae:,.2f}",
)

c2.metric(
    "RMSE",
    f"{rmse:,.2f}",
)

c3.metric(
    "R² Score",
    f"{r2:.3f}",
)

# -------------------------
# Actual vs Predicted
# -------------------------

st.subheader("Actual vs Predicted Sales")

results = pd.DataFrame(
    {
        "Date": forecast_df.iloc[
            split_index:
        ]["Date"],
        "Actual Sales": y_test.values,
        "Predicted Sales": predictions,
    }
)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=results["Date"],
        y=results["Actual Sales"],
        mode="lines",
        name="Actual",
    )
)

fig.add_trace(
    go.Scatter(
        x=results["Date"],
        y=results["Predicted Sales"],
        mode="lines",
        name="Predicted",
    )
)

fig.update_layout(
    title="Actual vs Predicted Weekly Sales",
    xaxis_title="Date",
    yaxis_title="Weekly Sales",
)

st.plotly_chart(
    fig,
    use_container_width=True,
)

# -------------------------
# Feature Importance
# -------------------------

st.subheader("Feature Importance")

importance = pd.DataFrame(
    {
        "Feature": features,
        "Importance": model.feature_importances_,
    }
)

importance = importance.sort_values(
    by="Importance",
    ascending=True,
)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Important Features",
)

st.plotly_chart(
    fig,
    use_container_width=True,
)

# -------------------------
# Prediction Table
# -------------------------

st.subheader("Prediction Results")

st.dataframe(results)

# -------------------------
# Download Results
# -------------------------

csv = results.to_csv(
    index=False,
)

st.download_button(
    label="⬇ Download Predictions",
    data=csv,
    file_name="sales_predictions.csv",
    mime="text/csv",
)

# -------------------------
# Future Forecast
# -------------------------

st.subheader("Next 12 Weeks Forecast")

last_row = forecast_df.iloc[-1].copy()

future_predictions = []

future_dates = pd.date_range(
    start=forecast_df["Date"].max()
    + pd.Timedelta(weeks=1),
    periods=12,
    freq="W",
)

lag = last_row["Weekly_Sales"]

rolling = (
    forecast_df["Weekly_Sales"]
    .tail(4)
    .mean()
)

for d in future_dates:

    sample = pd.DataFrame(
        {
            "Store": [last_row["Store"]],
            "Holiday_Flag": [0],
            "Temperature": [last_row["Temperature"]],
            "Fuel_Price": [last_row["Fuel_Price"]],
            "CPI": [last_row["CPI"]],
            "Unemployment": [
                last_row["Unemployment"]
            ],
            "Year": [d.year],
            "Month": [d.month],
            "Week": [d.isocalendar().week],
            "Quarter": [
                ((d.month - 1) // 3) + 1
            ],
            "Lag_1": [lag],
            "Rolling_Mean_4": [rolling],
        }
    )

    pred = model.predict(sample)[0]

    future_predictions.append(pred)

    lag = pred

forecast = pd.DataFrame(
    {
        "Date": future_dates,
        "Forecasted Sales": future_predictions,
    }
)

fig = px.line(
    forecast,
    x="Date",
    y="Forecasted Sales",
    markers=True,
    title="Forecast for Next 12 Weeks",
)

st.plotly_chart(
    fig,
    use_container_width=True,
)

st.dataframe(forecast)