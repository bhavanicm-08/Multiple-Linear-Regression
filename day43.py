import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'EngineSize': [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2700],
    'Mileage': [20, 18, 15, 14, 12, 10, 9, 8],
    'CarAge': [5, 4, 6, 3, 2, 2, 1, 1],
    'Price': [3, 4, 5, 6, 7, 8, 9, 10],
    'BrandValue': [3, 3, 4, 4, 5, 5, 6, 6] }

df = pd.DataFrame(data)
X = df[['EngineSize', 'Mileage', 'CarAge', 'BrandValue']]
y = df['Price']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

new_data = pd.DataFrame({
    'EngineSize': [1600],
    'Mileage': [14],
    'CarAge': [3],
    'BrandValue': [4] })

prediction = model.predict(new_data)
print("Predicted Car Price (in lakhs):", prediction[0])

y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)