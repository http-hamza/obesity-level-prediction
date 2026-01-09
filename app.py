import streamlit as st
from preprocess import Preprocessor
from predict import Predictor

# Setup
st.set_page_config(page_title="Health Predictor", layout="centered")
preprocessor = Preprocessor()
predictor = Predictor()

st.sidebar.header("Select Prediction Model")
model_choice = st.sidebar.radio("", ["Obesity Level", "Weight Change", "Body Fat %"])

# --------------------------
# OBESITY MODEL UI
# --------------------------
if model_choice == "Obesity Level":
    st.header("👨🏼‍⚕️Obesity Level Calculator")
    st.write("Enter your details to predict your obesity category.")
    
    with st.form("obesity_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age", 10, 100, 25)
            height = st.number_input("Height (m)", 1.0, 2.5, 1.75)
            weight = st.number_input("Weight (kg)", 30.0, 200.0, 70.0)
            family_hist = st.selectbox("Family History of Overweight", ["yes", "no"])
            favc = st.selectbox("High Caloric Food Consumption (FAVC)", ["yes", "no"])
            fcvc = st.slider("Veg Consumption Frequency (FCVC)", 1.0, 3.0, 2.0)
            ncp = st.slider("Number of Main Meals (NCP)", 1.0, 4.0, 3.0)

        with col2:
            caec = st.selectbox("Food between meals (CAEC)", ["no", "Sometimes", "Frequently", "Always"])
            smoke = st.selectbox("Smoker?", ["yes", "no"])
            ch2o = st.slider("Daily Water (L) (CH2O)", 1.0, 3.0, 2.0)
            scc = st.selectbox("Monitor Calories (SCC)", ["yes", "no"])
            faf = st.slider("Physical Activity Freq (FAF)", 0.0, 3.0, 1.0)
            tue = st.slider("Tech Usage Time (TUE)", 0.0, 2.0, 1.0)
            calc = st.selectbox("Alcohol (CALC)", ["no", "Sometimes", "Frequently", "Always"])
            mtrans = st.selectbox("Transport", ["Automobile", "Motorbike", "Bike", "Public_Transportation", "Walking"])

        submitted = st.form_submit_button("Predict")
        
        if submitted:
            input_data = {
                'Gender': gender, 'Age': age, 'Height': height, 'Weight': weight,
                'family_history_with_overweight': family_hist, 'FAVC': favc, 'FCVC': fcvc,
                'NCP': ncp, 'CAEC': caec, 'SMOKE': smoke, 'CH2O': ch2o, 'SCC': scc,
                'FAF': faf, 'TUE': tue, 'CALC': calc, 'MTRANS': mtrans
            }
            
            X, error = preprocessor.preprocess_obesity(input_data)
            
            if error:
                st.error(error)
            else:
                res, err = predictor.predict_obesity(X)
                if err: st.error(err)
                else: st.success(f"Result: **{res}**")

# --------------------------
# WEIGHT CHANGE UI
# --------------------------
elif model_choice == "Weight Change":
    st.header("🫃🏻Weight Change Predictor")
    
    with st.form("weight_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", 15, 90, 30)
            gender = st.selectbox("Gender", ["M", "F"])
            curr_weight = st.number_input("Current Weight (lbs)", 80.0, 400.0, 160.0)
            final_weight = st.number_input("Goal Weight (lbs)", 80.0, 400.0, 155.0)
            bmr = st.number_input("BMR (Calories)", 1000, 4000, 1800)
        
        with col2:
            daily_cals = st.number_input("Daily Calories Consumed", 500, 5000, 2000)
            surplus = st.number_input("Caloric Surplus/Deficit", -1000, 1000, -200)
            duration = st.number_input("Duration (weeks)", 1, 52, 4)
            stress = st.slider("Stress Level (1-10)", 1, 10, 5)
            
        activity = st.selectbox("Physical Activity", ['Sedentary', 'Lightly Active', 'Moderately Active', 'Very Active'])
        sleep = st.selectbox("Sleep Quality", ['Poor', 'Fair', 'Good', 'Excellent'])
        
        if st.form_submit_button("Predict"):
            input_data = {
                'Age': age, 'Gender': gender, 'Current Weight (lbs)': curr_weight,
                'BMR (Calories)': bmr, 'Daily Calories Consumed': daily_cals,
                'Daily Caloric Surplus/Deficit': surplus, 'Duration (weeks)': duration,
                'Stress Level': stress, 'Final Weight (lbs)': final_weight,
                'Physical Activity Level': activity, 'Sleep Quality': sleep
            }
            
            X, error = preprocessor.preprocess_weight_change(input_data)
            if error: st.error(error)
            else:
                res, err = predictor.predict_weight_change(X)
                if err: st.error(err)
                else: st.success(f"Predicted Weight Change: **{res} lbs**")

# --------------------------
# BODY FAT UI
# --------------------------
elif model_choice == "Body Fat %":
    st.header("🧬Body Fat Percentage Estimator")
    
    with st.form("bodyfat_form"):
        col1, col2 = st.columns(2)
        with col1:
            density = st.number_input("Density (e.g. 1.05)", 0.0, 2.0, 1.05, format="%.4f")
            age = st.number_input("Age", 10, 100, 25)
            weight = st.number_input("Weight (lbs)", 50.0, 300.0, 170.0)
            height = st.number_input("Height (inches)", 40.0, 90.0, 70.0)
            neck = st.number_input("Neck (cm)", 20.0, 60.0, 38.0)
        
        with col2:
            chest = st.number_input("Chest (cm)", 50.0, 150.0, 100.0)
            abdomen = st.number_input("Abdomen (cm)", 50.0, 160.0, 85.0)
            hip = st.number_input("Hip (cm)", 50.0, 160.0, 95.0)
            thigh = st.number_input("Thigh (cm)", 30.0, 100.0, 60.0)
            
        if st.form_submit_button("Estimate"):
            input_data = {
                'Density': density, 'Age': age, 'Weight': weight, 'Height': height,
                'Neck': neck, 'Chest': chest, 'Abdomen': abdomen, 'Hip': hip, 'Thigh': thigh
            }
            
            X, error = preprocessor.preprocess_bodyfat(input_data)
            if error: st.error(error)
            else:
                res, err = predictor.predict_bodyfat(X)
                if err: st.error(err)
                else: st.success(f"Estimated Body Fat: **{res}%**")