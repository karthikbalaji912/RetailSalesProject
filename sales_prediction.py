import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.linear_model import LinearRegression

os.makedirs("graphs", exist_ok=True)

# Load Dataset
df = pd.read_csv("retail_sales.csv")

print("\nDATASET")
print(df)

# Statistical Summary
print("\nSUMMARY")
print(df.describe())

# Correlation
print("\nCORRELATION")
print(df[['Sales','Advertising','Customers']].corr())

# Model
X = df[['Advertising','Customers']]
y = df['Sales']

model = LinearRegression()
model.fit(X, y)

# Prediction
future_data = [[13000, 350]]
predicted_sales = model.predict(future_data)

print("\nPredicted Future Sales:")
print(predicted_sales[0])

# Graph 1
plt.figure(figsize=(6,4))
plt.plot(df['Month'], df['Sales'], marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("graphs/sales_trend.png")
plt.close()

# Graph 2
plt.figure(figsize=(6,4))
plt.scatter(df['Advertising'], df['Sales'])
plt.title("Advertising vs Sales")
plt.xlabel("Advertising")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("graphs/advertising_sales.png")
plt.close()

# Graph 3
plt.figure(figsize=(6,4))
plt.scatter(df['Customers'], df['Sales'])
plt.title("Customers vs Sales")
plt.xlabel("Customers")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("graphs/customer_sales.png")
plt.close()

print("\nPROJECT COMPLETED")