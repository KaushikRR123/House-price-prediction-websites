
import os
import joblib
import pandas as pd

# Load trained Random Forest model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "house_price_model.pkl")

model = joblib.load(MODEL_PATH)


def predict_house_price(
    bedrooms,
    bathrooms,
    sqft_living,
    sqft_lot,
    floors,
    waterfront,
    view,
    condition,
    grade,
    sqft_above,
    sqft_basement,
    yr_built,
    yr_renovated,
    zipcode,
    lat,
    long,
    sale_year,
    sale_month,
    sqft_living15,
    sqft_lot15
):

    # Calculate additional features
    house_age = sale_year - yr_built
    is_renovated = int(yr_renovated > 0)
    has_basement = int(sqft_basement > 0)

    # Prepare input data
    house = pd.DataFrame([{
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": waterfront,
        "view": view,
        "condition": condition,
        "grade": grade,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "yr_built": yr_built,
        "yr_renovated": yr_renovated,
        "zipcode": zipcode,
        "lat": lat,
        "long": long,
        "sale_year": sale_year,
        "sale_month": sale_month,
        "house_age": house_age,
        "is_renovated": is_renovated,
        "has_basement": has_basement,
        "sqft_living15": sqft_living15,
        "sqft_lot15": sqft_lot15
    }])

    # Predict house price
    predicted_price = model.predict(house)[0]

    return round(float(predicted_price), 2)


# Example house prediction
if __name__ == "__main__":

    price = predict_house_price(
        bedrooms=3,
        bathrooms=2.0,
        sqft_living=1800,
        sqft_lot=5000,
        floors=1.0,
        waterfront=0,
        view=0,
        condition=3,
        grade=7,
        sqft_above=1400,
        sqft_basement=400,
        yr_built=2005,
        yr_renovated=0,
        zipcode=98003,
        lat=47.3,
        long=-122.3,
        sale_year=2015,
        sale_month=5,
        sqft_living15=1700,
        sqft_lot15=5000
    )

    print("\nHOUSE PRICE PREDICTION")
    print("----------------------")
    print(f"Estimated Price: ${price:,.2f}")
