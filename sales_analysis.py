import pandas as pd

# =========================================================
# SALES DATA ANALYSIS PROJECT
# =========================================================

# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

df = pd.read_csv(r"C:\Users\sd\OneDrive\Documents\Desktop\Sales_Data_Analysis_Project\train.csv")

# =========================================================
# BASIC CLEANING
# =========================================================

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print(df.info())

# Remove duplicate rows
df = df.drop_duplicates()

# =========================================================
# FIX DATA TYPES
# =========================================================

# Convert Sales column to numeric
df["Sales"] = pd.to_numeric(
    df["Sales"],
    errors="coerce"
)

# Convert date columns to datetime
date_cols = ["Order Date", "Ship Date"]

df[date_cols] = df[date_cols].apply(
    pd.to_datetime,
    errors="coerce"
)

# =========================================================
# HANDLE MISSING VALUES
# =========================================================

df["Sales"] = df["Sales"].fillna(
    df["Sales"].mean()
)

df["City"] = df["City"].fillna(
    df["City"].mode()[0]
)

# =========================================================
# FEATURE ENGINEERING
# =========================================================

# Date Features
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.month
df["Month Name"] = df["Order Date"].dt.month_name()
df["Quarter"] = df["Order Date"].dt.to_period("Q")
df["Year-Month"] = df["Order Date"].dt.to_period("M")
df["Order Day Name"] = df["Order Date"].dt.day_name()

# String Features
df["City Length"] = df["City"].str.len()

df["Upper Category"] = (
    df["Category"]
    .fillna("")
    .str.upper()
)

df["Customer Initial"] = (
    df["Customer Name"]
    .str[0]
)

# =========================================================
# SALES RANGE CLASSIFICATION
# =========================================================

df["Sales Range"] = pd.cut(
    df["Sales"],
    bins=[0,1000,2000,3000,4000,5000,6000,7000,8000],
    labels=[
        "Very Low",
        "Low",
        "Medium",
        "Mid",
        "High",
        "Very High",
        "Excellent",
        "Premium"
    ]
)

# =========================================================
# BASIC SALES ANALYSIS
# =========================================================

print("\n" + "=" * 60)
print("REGION WISE SALES")
print("=" * 60)

region_sales = (
    df.groupby("Region")["Sales"]
      .sum()
      .sort_values(ascending=False)
)

print(region_sales)

print("\n" + "=" * 60)
print("TOP 10 SALES CITIES")
print("=" * 60)

top_cities = (
    df.groupby("City")["Sales"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

print(top_cities)

print("\n" + "=" * 60)
print("CITY WITH HIGHEST AVERAGE SALES")
print("=" * 60)

highest_avg_city = (
    df.groupby("City")["Sales"]
      .mean()
      .idxmax()
)

print(highest_avg_city)

print("\n" + "=" * 60)
print("STATE WITH LOWEST SALES")
print("=" * 60)

lowest_sales_state = (
    df.groupby("State")["Sales"]
      .sum()
      .idxmin()
)

print(lowest_sales_state)

print("\n" + "=" * 60)
print("ORDERS IN EACH CITY")
print("=" * 60)

orders_city = (
    df.groupby("City")["Order ID"]
      .nunique()
      .sort_values(ascending=False)
)

print(orders_city)

# =========================================================
# CUSTOMER ANALYSIS
# =========================================================

df["Customer Total Sales"] = (
    df.groupby("Customer Name")["Sales"]
      .transform("sum")
)

print("\n" + "=" * 60)
print("TOP 5 CUSTOMERS")
print("=" * 60)

top_customers = (
    df.groupby("Customer Name")["Sales"]
      .sum()
      .sort_values(ascending=False)
      .head(5)
)

print(top_customers)

# Sean Miller category analysis
sean_miller_sales = (
    df[df["Customer Name"] == "Sean Miller"]
      .groupby("Category")["Sales"]
      .sum()
      .sort_values(ascending=False)
)

print("\n" + "=" * 60)
print("SEAN MILLER CATEGORY ANALYSIS")
print("=" * 60)

print(sean_miller_sales)

# Repeat Customer
df["Repeat Customer"] = (
    df.groupby("Customer Name")["Customer Name"]
      .transform("count") > 1
)

# =========================================================
# REPEAT CUSTOMER TREND
# =========================================================

customer_orders = (
    df.groupby(["Year-Month", "Customer Name"])
      .size()
      .reset_index(name="Order Count")
)

customer_orders["Repeat Customer"] = (
    customer_orders["Order Count"] > 1
)

repeat_trend = (
    customer_orders.groupby("Year-Month")["Repeat Customer"]
      .sum()
)

print("\n" + "=" * 60)
print("REPEAT CUSTOMER TREND")
print("=" * 60)

print(repeat_trend)

# =========================================================
# CITY WITH MOST REPEAT CUSTOMERS
# =========================================================

city_repeat = (
    df.groupby("City")["Repeat Customer"]
      .sum()
      .sort_values(ascending=False)
)

print("\n" + "=" * 60)
print("CITY WITH HIGHEST REPEAT CUSTOMERS")
print("=" * 60)

print(city_repeat.head())

# =========================================================
# MONTHLY SALES TREND
# =========================================================

monthly_sales = (
    df.groupby("Year-Month")["Sales"]
      .sum()
      .sort_index()
)

print("\n" + "=" * 60)
print("MONTHLY SALES TREND")
print("=" * 60)

print(monthly_sales)

print("\nHighest Sales Month:")
print(monthly_sales.idxmax())

print("\nLowest Sales Month:")
print(monthly_sales.idxmin())

# =========================================================
# MONTHLY GROWTH ANALYSIS
# =========================================================

monthly_growth = (
    monthly_sales.pct_change() * 100
)

print("\n" + "=" * 60)
print("MONTHLY GROWTH %")
print("=" * 60)

print(monthly_growth)

print("\nSudden Growth Above 30%:")

sudden_growth = monthly_growth[
    monthly_growth > 30
]

print(sudden_growth)

# =========================================================
# TREND LABELS
# =========================================================

def trend_label(x):

    if x > 0:
        return "Increase"

    elif x < 0:
        return "Decrease"

    return "No Change"

trend_result = monthly_growth.apply(trend_label)

print("\n" + "=" * 60)
print("TREND LABELS")
print("=" * 60)

print(trend_result)

# =========================================================
# MOVING AVERAGE ANALYSIS
# =========================================================

moving_avg = (
    monthly_sales
    .rolling(window=3)
    .mean()
)

print("\n" + "=" * 60)
print("3-MONTH MOVING AVERAGE")
print("=" * 60)

print(moving_avg)

# =========================================================
# BASIC SALES PREDICTION
# =========================================================

prediction = monthly_sales.tail(3).mean()

print("\n" + "=" * 60)
print("PREDICTED NEXT MONTH SALES")
print("=" * 60)

print(round(prediction, 2))

# =========================================================
# CITY TREND ANALYSIS
# =========================================================

city_pivot = (
    df.groupby(["Year-Month", "City"])["Sales"]
      .sum()
      .unstack()
)

city_growth = city_pivot.pct_change() * 100

city_growth_total = city_growth.sum()

print("\n" + "=" * 60)
print("CITY IMPROVEMENT ANALYSIS")
print("=" * 60)

print(city_growth_total.sort_values(ascending=False).head(5))

print("\nCities Showing Decline:")

print(city_growth_total.sort_values().head(5))

# =========================================================
# HIGH VALUE SALES ANALYSIS
# =========================================================

high_sales_city = (
    df[df["Sales"] > 1000]
      .groupby("City")["Sales"]
      .sum()
      .sort_values(ascending=False)
)

print("\n" + "=" * 60)
print("CITY WITH HIGHEST HIGH-VALUE ORDERS")
print("=" * 60)

print(high_sales_city.head())

# =========================================================
# STATE SALES DECLINE ANALYSIS
# =========================================================

state_pivot = (
    df.groupby(["Year-Month", "State"])["Sales"]
      .sum()
      .unstack()
)

state_growth = state_pivot.pct_change() * 100

state_growth_total = state_growth.sum()

print("\n" + "=" * 60)
print("STATE WITH SALES DECLINE")
print("=" * 60)

print(state_growth_total.idxmin())

# =========================================================
# QUARTERLY ANALYSIS
# =========================================================

print("\n" + "=" * 60)
print("QUARTERLY REGION ANALYSIS")
print("=" * 60)

region_analysis = (
    df.groupby(["Quarter", "Region"])["Sales"]
      .sum()
      .unstack()
)

print(region_analysis)

print("\n" + "=" * 60)
print("QUARTERLY CATEGORY ANALYSIS")
print("=" * 60)

category_analysis = (
    df.groupby(["Quarter", "Category"])["Sales"]
      .sum()
      .unstack()
)

print(category_analysis)

print("\n" + "=" * 60)
print("QUARTERLY SEGMENT ANALYSIS")
print("=" * 60)

segment_analysis = (
    df.groupby(["Quarter", "Segment"])["Sales"]
      .sum()
      .unstack()
)

print(segment_analysis)

# =========================================================
# DELIVERY ANALYSIS
# =========================================================

df["Delivery Days"] = (
    df["Ship Date"] - df["Order Date"]
).dt.days

def categorize_delivery(days):

    if pd.isna(days):
        return "Unknown"

    elif days <= 2:
        return "Fast"

    elif 3 <= days <= 5:
        return "Medium"

    return "Slow"

df["Order Speed Category"] = (
    df["Delivery Days"]
    .apply(categorize_delivery)
)

fastest_delivery = (
    df[df["Order Speed Category"] == "Fast"]
      .groupby("City")["Order Speed Category"]
      .count()
      .sort_values(ascending=False)
)

print("\n" + "=" * 60)
print("FASTEST DELIVERY CITIES")
print("=" * 60)

print(fastest_delivery.head())

# Delivery vs repeat customers
delivery_repeat = (
    df.groupby("Order Speed Category")["Repeat Customer"]
      .mean()
      .sort_values(ascending=False)
)

print("\n" + "=" * 60)
print("DELIVERY SPEED VS REPEAT CUSTOMERS")
print("=" * 60)

print(delivery_repeat)

# =========================================================
# WEEKEND ANALYSIS
# =========================================================

df["Weekend"] = (
    df["Order Date"].dt.dayofweek >= 5
)

df["Weekend High Sales"] = (
    df["Weekend"]
    & (df["Sales"] > 1000)
)

weekend_sales = (
    df.groupby(["City", "Weekend"])["Sales"]
      .sum()
      .reset_index()
)

print("\n" + "=" * 60)
print("WEEKEND SALES CITY-WISE")
print("=" * 60)

print(weekend_sales)

# =========================================================
# WEEKDAY VS WEEKEND SALES
# =========================================================

df["Type"] = df["Order Day Name"].apply(
    lambda x:
    "Weekend"
    if x in ["Saturday", "Sunday"]
    else "Weekday"
)

sales_compare = (
    df.groupby("Type")["Sales"]
      .sum()
)

print("\n" + "=" * 60)
print("WEEKDAY VS WEEKEND SALES")
print("=" * 60)

print(sales_compare)

# =========================================================
# SEGMENT ANALYSIS
# =========================================================

print("\n" + "=" * 60)
print("SEGMENT SALES ANALYSIS")
print("=" * 60)

segment_sales = (
    df.groupby("Segment")["Sales"]
      .sum()
)

print(segment_sales)

# =========================================================
# FINAL DATASET PREVIEW
# =========================================================

print("\n" + "=" * 60)
print("FINAL DATASET PREVIEW")
print("=" * 60)

print(df.head())
