import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Page settings
st.set_page_config(page_title="AI Disease Prediction", page_icon="🩺")

# ---------- CSS STYLE ----------
st.markdown("""
<style>

/* Hide Streamlit menu/header */
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}

/* Background */
.stApp{
background-color:#0f172a;
color:white;
font-family: Helvetica, Arial, sans-serif;
}

/* Page width and spacing */
.block-container{
padding-top:40px;
max-width:700px;
}

/* Title */
.title{
text-align:center;
font-size:40px;
font-weight:700;
margin-bottom:5px;
}

/* Subtitle */
.subtitle{
text-align:center;
color:#cbd5e1;
margin-bottom:30px;
}

/* Input box */
.stTextInput>div>div>input{
background:#1e293b;
color:white;
border-radius:10px;
border:1px solid #475569;
padding:12px;
}

/* Button */
.stButton>button{
background:#22c55e;
color:white;
border-radius:10px;
height:45px;
width:200px;
font-size:16px;
}

.stButton>button:hover{
background:#16a34a;
}

/* Result box */
.result-box{
background:#10b981;
padding:12px;
border-radius:10px;
text-align:center;
font-size:18px;
margin-top:15px;
}

/* Warning box */
.warning-box{
background:#facc15;
color:black;
padding:10px;
border-radius:10px;
margin-top:15px;
}

</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.markdown('<div class="title">🩺 AI Disease Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Smart Health Assistant</div>', unsafe_allow_html=True)

# ---------- LOAD DATA ----------
data = pd.read_csv("Training.csv")

X = data.drop("prognosis", axis=1)
y = data["prognosis"]

model = RandomForestClassifier()
model.fit(X, y)

symptoms = list(X.columns)

# ---------- HEALTH SUGGESTIONS ----------
suggestions = {

"Fungal infection":[
"✔ Keep affected area clean and dry",
"✔ Avoid scratching",
"✔ Use antifungal medication if prescribed"
],

"GERD":[
"✔ Avoid spicy and fatty foods",
"✔ Eat smaller meals",
"✔ Avoid lying down immediately after eating"
],

"Allergy":[
"✔ Avoid dust and pollen",
"✔ Use antihistamines",
"✔ Consult a doctor if symptoms worsen"
]

}

# ---------- INPUT ----------
symptom_input = st.text_input(
"Enter your symptoms (comma separated)",
placeholder="Example: itching, skin_rash"
)

# ---------- PREDICTION ----------
if st.button("🔍 Predict Disease"):

    user_symptoms = symptom_input.lower().split(",")

    input_data = [0] * len(symptoms)

    for symptom in user_symptoms:

        symptom = symptom.strip()

        if symptom in symptoms:
            index = symptoms.index(symptom)
            input_data[index] = 1

    prediction = model.predict([input_data])
    disease = prediction[0]

    st.markdown(
        f'<div class="result-box">Predicted Disease: {disease}</div>',
        unsafe_allow_html=True
    )

    if disease in suggestions:

        st.markdown("### Health Suggestions")

        for tip in suggestions[disease]:
            st.write(tip)

    st.markdown(
        '<div class="warning-box">⚠ This is an AI prediction. Please consult a doctor for medical advice.</div>',
        unsafe_allow_html=True
    )