from model import LinearRegressionFromScratch

# --- 1. Prepare the Data ---
# x = House size (scaled down: 1.0 means 1000 sq ft, 2.0 means 2000 sq ft)
# y = Real price (scaled down: 150.0 means $150k, 250.0 means $250k)
house_sizes = [1.0, 2.0, 3.0]     
real_prices = [150.0, 250.0, 350.0] 

# --- 2. Initialize Our Custom Model ---
model = LinearRegressionFromScratch()

print("Starting training process...")
print(f"Initial guesses before training: m = {model.m}, c = {model.c}")
print("-" * 40)

# --- 3. Train the Model (The Correction Loop) ---
# We tell it to study the data 1000 times, taking tiny steps of 0.01
model.fit(house_sizes, real_prices, epochs=1000, lr=0.01)

print("-" * 40)
print("--- Training Complete! ---")
print(f"Final learned pattern from data: y = {model.m:.2f}x + {model.c:.2f}")
print(f"This means: Price per 1 unit of size = ${model.m:.2f}k, Base land cost = ${model.c:.2f}k")
print("-" * 40)

# --- 4. Test the Model on an Unknown House ---
# Let's predict the price of a house that is 4000 sq ft (4.0)
test_size = 4.0
prediction = model.predict(test_size)

print(f"Making a prediction for a new house of size {test_size} (4000 sq ft)...")
print(f"Predicted Price: ${prediction:.2f}k")