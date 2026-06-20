
# =====================================================
# PROJECT 2 - EXPLORATORY DATA ANALYSIS (EDA)
# DecodeLabs Internship Task
# Dataset: sales_dataset_35_rows.csv
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 2: LOAD DATASET
df = pd.read_csv("sales_dataset.csv")

print("\n========== DATASET PREVIEW ==========")
print(df.head())

# STEP 3: DATASET OVERVIEW
print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFO ==========")
print(df.info())

# STEP 4: CHECK FOR MISSING VALUES
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# STEP 5: DESCRIPTIVE STATISTICS
print("\n========== DESCRIPTIVE STATISTICS ==========")
print(df.describe())

# STEP 6: CALCULATE MEAN, MEDIAN, MODE
print("Mean Age:", df['Age'].mean())
print("Median Age:", df['Age'].median())
print("Mode Age:", df['Age'].mode()[0])

# STEP 7: PRODUCT SALES ANALYSIS
product_sales = df.groupby('Product')['Quantity'].sum()
product_sales.plot(kind='bar')
plt.title("Total Quantity Sold By Product")
plt.show()

# STEP 8: CITY-WISE ANALYSIS
city_orders = df['City'].value_counts()
city_orders.plot(kind='bar')
plt.title("Number of Orders By City")
plt.show()

# STEP 9: STATUS ANALYSIS
status_counts = df['Status'].value_counts()
status_counts.plot(kind='pie', autopct='%1.1f%%')
plt.title("Order Status Distribution")
plt.ylabel("")
plt.show()

# STEP 10: PRICE DISTRIBUTION
sns.histplot(df['Price'], bins=10, kde=True)
plt.title("Price Distribution")
plt.show()

# STEP 11: OUTLIER DETECTION
sns.boxplot(x=df['Price'])
plt.title("Price Outliers")
plt.show()

# STEP 12: CORRELATION ANALYSIS
correlation_matrix = df[['Age','Price','Quantity']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

print("EDA Completed Successfully")
