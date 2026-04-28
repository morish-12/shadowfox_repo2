import joblib
import pandas as pd
import argparse
from datetime import datetime

def predict_cli():
    parser = argparse.ArgumentParser(description="Predict car selling price")
    parser.add_argument('--fuel', required=True, choices=['Petrol', 'Diesel', 'CNG'])
    parser.add_argument('--seller', required=True, choices=['Dealer', 'Individual'])
    parser.add_argument('--transmission', required=True, choices=['Manual', 'Automatic'])
    parser.add_argument('--present_price', required=True, type=float, help='Showroom price in lakhs')
    parser.add_argument('--kms', required=True, type=float, help='Kilometers driven')
    parser.add_argument('--year', required=True, type=int, help='Year of manufacture')
    parser.add_argument('--owner', required=True, type=int, help='Number of previous owners')
    
    args = parser.parse_args()
    
    # Load model
    model = joblib.load('models/car_price_model.pkl')
    
    # Calculate years of service
    current_year = datetime.now().year
    years_service = current_year - args.year
    
    # Create DataFrame
    input_df = pd.DataFrame([[
        args.present_price, args.kms, years_service, args.owner,
        args.fuel, args.seller, args.transmission
    ]], columns=['Present_Price', 'Kms_Driven', 'Years_Service', 'Owner',
                 'Fuel_Type', 'Seller_Type', 'Transmission'])
    
    pred = model.predict(input_df)[0]
    print(f"\n🚗 Predicted Selling Price: ₹{pred:.2f} Lakhs")

if __name__ == "__main__":
    predict_cli()