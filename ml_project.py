import pandas as pd

df = pd.read_csv("ml_student_performance.csv")

print(df.head())

from sklearn.model_selection import train_test_split

# Features (input)
X = df[['Hours_Studied', 'Sleep_Hours', 'Attendance_%']]

# Target (output)
y = df['Marks']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

from sklearn.linear_model import LinearRegression

model = LinearRegression()

# Train model
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(predictions[:5])

from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predictions)

print("Mean Squared Error:", mse)


# Graph
import matplotlib.pyplot as plt

plt.scatter(y_test, predictions)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted")
plt.show()