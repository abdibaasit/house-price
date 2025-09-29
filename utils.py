import pandas as pd
import joblib
import json

CURRENT_YEAR = 2025
TRAIN_COLS = json.load(open("models/house_price_train_cols.json"))
SCALER = joblib.load("models/house_price_scaler.pkl")


def prepare_features_from_row(record: dict) -> pd.DataFrame:
    size = float(record.get("Size_sqft", 0.0))
    beds = float(record.get("Bedrooms", 0.0))
    bath = float(record.get("Bathrooms", 0.0))
    year_built = int(record.get("YearBuilt", CURRENT_YEAR))
    loc = str(record.get("Location", "City"))

    hause_age = CURRENT_YEAR - year_built
    rooms_per_1000sqft = (beds + bath) / (size / 1000) if size else 0.0
    size_per_bedroom = size / beds if beds else 0.0
    is_city = 1 if loc.lower() == "City" else 0

    row = {col: 0.0 for col in TRAIN_COLS}
    for name, val in [
        ("Size_sqft", size),
        ("Bedrooms", beds),
        ("Bathrooms", bath),
        ("YearBuilt", year_built),
        # (f"Location_{loc}", 1),
        ("HouseAge", hause_age),
        ("Rooms_per_1000sqft", rooms_per_1000sqft),
        ("Size_per_Bedroom", size_per_bedroom),
        ("Is_City", is_city),
    ]:
        if name in row:
            row[name] = float(val)
    loc_col = f'Location_{loc}'
    if loc_col in row:
        row[loc_col] = 1.0
    df_one = pd.DataFrame([row], columns=TRAIN_COLS)

    if hasattr(SCALER, "feature_names_in_"):
        cols_to_scale = list(SCALER.feature_names_in_)
        df_one[cols_to_scale] = SCALER.transform(df_one[cols_to_scale])
    return df_one
