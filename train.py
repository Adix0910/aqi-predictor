# train.py
# train.py
# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

print("Starting model training script...")

# === 1. Load Data ===
try:
    df = pd.read_csv('AirQuality.csv', sep=';', decimal=',', na_values=['-200'])
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Error: AirQuality.csv not found.")
    print("Please make sure the file is in the project folder.")
    exit()

# === 2. Basic Cleaning ===
df = df[['Date', 'Time', 'CO(GT)', 'T', 'RH']]
df.dropna(how='all', inplace=True) # Drop rows where ALL columns are missing
df.dropna(subset=['Date', 'Time'], inplace=True) # Drop rows if Date or Time is missing

# === 3. Create Datetime Index (The FIX) ===
# FIX: Replace dots with colons in the 'Time' column to create a standard format
df['Time'] = df['Time'].str.replace('.', ':', regex=False)

# Now combine 'Date' and 'Time' and convert to datetime
df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True)
df = df.set_index('datetime')
df = df.drop(columns=['Date', 'Time'])

# === 4. Resample Data ===
df_daily = df.resample('D').mean()
df_daily.fillna(method='ffill', inplace=True) 

# === 5. Feature Engineering ===
df_daily['CO_tomorrow'] = df_daily['CO(GT)'].shift(-1)
df_daily['CO_today'] = df_daily['CO(GT)']
df_daily['T_today'] = df_daily['T']
df_daily['RH_today'] = df_daily['RH']

# === 6. Finalize Dataset ===
df_final = df_daily.dropna()
if df_final.empty:
    print("Error: The dataframe is empty after processing. Please check the CSV file.")
    exit()
    
features = ['CO_today', 'T_today', 'RH_today']
target = 'CO_tomorrow'
X = df_final[features]
y = df_final[target]

# === 7. Train-Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
print(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples.")

# === 8. Train the Model ===
print("Training XGBoost Regressor...")
model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print(f"Model R^2 Score on Test Data: {score:.2f}")

# === 9. Save the Model ===
joblib.dump(model, 'aqi_model.joblib')

print("---------------------------------")
print("✅ Model training complete!")
print("Model saved as 'aqi_model.joblib'")
print("---------------------------------")
