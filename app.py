import streamlit as st
import pandas as pd
import plotly.express as px
from prophet import Prophet

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Business Intelligence Dashboard", layout="wide")
st.title("📈 Business Intelligence Dashboard with Forecasting")

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("superstore.csv", encoding="ISO-8859-1")

    # 🧹 Clean column names (remove spaces and unify case)
    df.columns = df.columns.str.strip().str.title()

    # Convert date columns safely
    if 'Order Date' in df.columns:
        df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')
    if 'Ship Date' in df.columns:
        df['Ship Date'] = pd.to_datetime(df['Ship Date'], dayfirst=True, errors='coerce')

    # Drop rows where Order Date is missing
    df = df.dropna(subset=['Order Date'])

    return df

df = load_data()

# ------------------ SIDEBAR FILTERS ------------------
st.sidebar.header("🔍 Filters")

# Handle missing columns safely
region = df["Region"].unique() if "Region" in df.columns else []
category = df["Category"].unique() if "Category" in df.columns else []

region = st.sidebar.multiselect("Select Region", region, default=region)
category = st.sidebar.multiselect("Select Category", category, default=category)

# Apply filters
filtered_df = df.copy()
if "Region" in df.columns:
    filtered_df = filtered_df[filtered_df["Region"].isin(region)]
if "Category" in df.columns:
    filtered_df = filtered_df[filtered_df["Category"].isin(category)]

# ------------------ KPI METRICS ------------------
st.markdown("## 📊 Key Performance Indicators")

# Safe calculations with fallback
total_sales = filtered_df["Sales"].sum() if "Sales" in filtered_df.columns else 0
total_profit = filtered_df["Profit"].sum() if "Profit" in filtered_df.columns else 0
avg_discount = filtered_df["Discount"].mean() if "Discount" in filtered_df.columns else 0

col1, col2, col3 = st.columns(3)
col1.metric("💰 Total Sales", f"${total_sales:,.0f}")
col2.metric("📈 Total Profit", f"${total_profit:,.0f}")
col3.metric("🏷️ Average Discount", f"{avg_discount*100:.2f}%")

# ------------------ SALES TREND ------------------
if "Order Date" in filtered_df.columns and "Sales" in filtered_df.columns:
    st.subheader("📅 Monthly Sales Trend")

    monthly_sales = (
        filtered_df.groupby(pd.Grouper(key='Order Date', freq='M'))['Sales']
        .sum()
        .reset_index()
        .sort_values('Order Date')
    )

    fig1 = px.line(
        monthly_sales,
        x='Order Date',
        y='Sales',
        title='Monthly Sales Over Time',
        markers=True,
        labels={'Order Date': 'Month', 'Sales': 'Total Sales ($)'}
    )
    st.plotly_chart(fig1, use_container_width=True)
else:
    st.warning("⚠️ 'Order Date' or 'Sales' column missing — cannot plot trend.")

# ------------------ FORECASTING ------------------
if "Order Date" in filtered_df.columns and "Sales" in filtered_df.columns:
    st.subheader("🔮 Sales Forecasting (Prophet Model)")

    if len(monthly_sales) < 6:
        st.warning("⚠️ Not enough data to perform forecasting. Please select more data or a wider range.")
    else:
        n_months = st.slider("Select months to forecast:", 1, 12, 6)

        forecast_df = monthly_sales.rename(columns={"Order Date": "ds", "Sales": "y"})

        # Initialize Prophet model
        m = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=False)
        m.fit(forecast_df)

        # Predict future sales
        future = m.make_future_dataframe(periods=n_months, freq='M')
        forecast = m.predict(future)

        # Plot forecast
        fig2 = px.line(
            forecast,
            x='ds',
            y='yhat',
            title=f"Forecast for Next {n_months} Months",
            labels={'ds': 'Date', 'yhat': 'Predicted Sales ($)'},
        )
        fig2.add_scatter(
            x=forecast_df['ds'],
            y=forecast_df['y'],
            mode='markers',
            name='Actual Sales',
            opacity=0.7
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.write("### 📄 Forecasted Data (Next Months)")
        st.dataframe(
            forecast.tail(n_months)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
            .rename(columns={
                "ds": "Date",
                "yhat": "Predicted Sales",
                "yhat_lower": "Lower Bound",
                "yhat_upper": "Upper Bound"
            })
        )
else:
    st.warning("⚠️ Forecasting skipped — missing required columns ('Order Date' or 'Sales').")

# ------------------ FOOTER ------------------
st.markdown("---")
st.caption("📊 Built with Streamlit, Prophet, and Plotly | Business Analytics Dashboard © 2025")
