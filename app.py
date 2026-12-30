"""Used car price estimator using svr.pkl. Run with:  python -m streamlit run app.py"""
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
# Values from cars.csv, in the sorted order LabelEncoder used in the notebook
CARS = {
    'Audi': ['A3', 'A4', 'A5', 'A6', 'Q3', 'Q7'],
    'BMW': ['3 Series', '5 Series', '7 Series', 'X1', 'X3', 'X5'],
    'Ford': ['Aspire', 'EcoSport', 'Endeavour', 'Figo', 'Mustang', 'Ranger'],
    'Honda': ['BR-V', 'City', 'Civic', 'WR-V'],
    'Hyundai': ['Creta', 'Elantra', 'Santro', 'Sonata', 'Venue', 'Verna'],
    'Mahindra': ['Scorpio', 'Thar', 'XUV300'],
    'Maruti': ['Ertiga', 'S-Cross', 'Swift', 'Vitara'],
    'Mercedes': ['C-Class', 'E-Class', 'GLA', 'GLC', 'GLE'],
    'Tata': ['Altroz', 'Harrier', 'Nexon', 'Safari', 'Tiago', 'Tigor'],
    'Toyota': ['Camry', 'Corolla', 'Fortuner', 'Innova', 'Innova Crysta', 'Yaris'],
    'Volkswagen': ['Ameo', 'Passat', 'Polo', 'T-Roc', 'Tiguan', 'Vento'],
}
BRANDS = sorted(CARS)
MODELS = sorted(m for models in CARS.values() for m in models)
FUEL_TYPE = ['Diesel', 'Petrol']
TRANSMISSION = ['Automatic', 'Manual']
OWNER_TYPE = ['First', 'Second', 'Third']
SEATS = [4, 5, 7]

st.set_page_config(page_title="Car Price Estimator", page_icon="🚘", layout="centered")
for key, value in {"base": "light", "primaryColor": "#1F3A5F", "backgroundColor": "#F7F8FA",
                   "secondaryBackgroundColor": "#FFFFFF", "textColor": "#1C2430"}.items():
    st._config.set_option(f"theme.{key}", value)

st.markdown("""
<style>
[data-testid="stHeader"] {background: transparent;}
.title {border-bottom: 3px solid #1F3A5F; padding-bottom: 12px; margin-bottom: 18px;}
.title h1 {margin: 0; padding: 0; font-size: 2rem;}
.title p {margin: 4px 0 0; color: #6B7482;}
[data-testid="stForm"] {background: white; border: 1px solid #E3E7ED; border-radius: 14px;
    padding: 24px; box-shadow: 0 4px 18px rgba(28,36,48,.06);}
.result {background: #1F3A5F; color: white; border-radius: 14px; padding: 24px;
    text-align: center; animation: rise .6s ease both;}
.result div {font-size: 2.4rem; font-weight: 700;}
@keyframes rise {from {opacity: 0; transform: translateY(14px);} to {opacity: 1; transform: none;}}
</style>
<div class="title"><h1>Car Price Estimator</h1><p>Enter the car details to estimate its resale price.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    with open(HERE / "svr.pkl", "rb") as f:
        return pickle.load(f)


def rupees(value):
    s = str(int(value))
    head, tail = s[:-3], s[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(groups + [tail])


if not (HERE / "svr.pkl").exists():
    st.error("Put svr.pkl in the same folder as app.py.")
    st.stop()

model = load_model()

# Brand sits outside the form so the model list updates immediately
brand = st.selectbox("Brand", BRANDS)

with st.form("details"):
    left, right = st.columns(2)
    name = left.selectbox("Model", CARS[brand])
    year = left.number_input("Year", 2000, 2026, 2018)
    km = left.number_input("Kilometers driven", 0, 500000, 30000, 1000)
    fuel = left.selectbox("Fuel type", FUEL_TYPE)
    gear = left.selectbox("Transmission", TRANSMISSION)
    owner = right.selectbox("Owner type", OWNER_TYPE)
    mileage = right.number_input("Mileage (km/l)", 1, 60, 18)
    engine = right.number_input("Engine (cc)", 500, 8000, 1498)
    power = right.number_input("Power (bhp)", 30, 800, 110)
    seats = right.selectbox("Seats", SEATS, index=1)
    submitted = st.form_submit_button("Estimate price", type="primary", width="stretch")

if submitted:
    row = {"Brand": brand, "Model": name, "Year": year, "Kilometers_Driven": km,
           "Fuel_Type": fuel, "Transmission": gear, "Owner_Type": owner, "Mileage": mileage,
           "Engine": engine, "Power": power, "Seats": seats}
    # Text to number, as in the notebook
    for column, values in [("Brand", BRANDS), ("Model", MODELS), ("Fuel_Type", FUEL_TYPE),
                           ("Transmission", TRANSMISSION), ("Owner_Type", OWNER_TYPE)]:
        row[column] = values.index(row[column])
    price = model.predict(pd.DataFrame([row]))[0]
    st.markdown(f'<div class="result">Estimated price<div>{rupees(price)}</div></div>', unsafe_allow_html=True)
    st.caption("This is a rough estimate from a small dataset. The saved model can only return prices it saw in training.")