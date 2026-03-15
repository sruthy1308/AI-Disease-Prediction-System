import pandas as pd
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()

# Load dataset
data = pd.read_csv("Training.csv")

# Separate features and target
X = data.drop("prognosis", axis=1)
y = data["prognosis"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

suggestions = {

"Fungal infection": [
"Keep the affected area clean and dry",
"Avoid scratching",
"Consult a dermatologist if it spreads"
],

"Allergy": [
"Avoid allergens like dust or pollen",
"Drink plenty of water",
"Use antihistamines if prescribed"
],

"GERD": [
"Avoid spicy and fatty foods",
"Eat smaller meals",
"Avoid lying down immediately after eating"
],

"Chronic cholestasis": [
"Avoid alcohol",
"Follow a low-fat diet",
"Consult a liver specialist"
],

"Drug Reaction": [
"Stop the suspected medication immediately",
"Consult a doctor",
"Seek medical help if symptoms worsen"
],

"Peptic ulcer disease": [
"Avoid spicy foods",
"Reduce stress",
"Consult a gastroenterologist"
],

"AIDS": [
"Consult a healthcare professional immediately",
"Maintain a healthy immune-supporting diet",
"Follow prescribed antiviral treatment"
],

"Diabetes": [
"Monitor blood sugar regularly",
"Exercise regularly",
"Maintain a balanced low-sugar diet"
],

"Bronchial Asthma": [
"Avoid dust and smoke",
"Use inhalers as prescribed",
"Practice breathing exercises"
],

"Gastroenteritis": [
"Drink plenty of fluids",
"Eat light foods like rice and bananas",
"Consult a doctor if dehydration occurs"
],

"Hypertension": [
"Reduce salt intake",
"Exercise regularly",
"Manage stress"
],

"Migraine": [
"Rest in a quiet dark room",
"Avoid stress and triggers",
"Stay hydrated"
],

"Cervical spondylosis": [
"Maintain proper posture",
"Do neck exercises",
"Consult a physiotherapist"
],

"Paralysis": [
"Seek immediate medical attention",
"Physical therapy is important",
"Follow rehabilitation exercises"
],

"Jaundice": [
"Drink plenty of fluids",
"Avoid alcohol",
"Eat a healthy liver-friendly diet"
],

"Malaria": [
"Take prescribed antimalarial medication",
"Use mosquito protection",
"Stay hydrated"
],

"Chicken pox": [
"Avoid scratching the blisters",
"Take rest",
"Consult doctor if fever is severe"
],

"Dengue": [
"Drink lots of fluids",
"Take adequate rest",
"Seek medical attention immediately"
],

"Typhoid": [
"Take prescribed antibiotics",
"Drink boiled water",
"Eat light nutritious food"
],

"Hepatitis A": [
"Maintain good hygiene",
"Avoid alcohol",
"Eat a balanced diet"
],

"Hepatitis B": [
"Consult a liver specialist",
"Avoid alcohol",
"Follow prescribed antiviral treatment"
],

"Hepatitis C": [
"Seek medical treatment",
"Avoid alcohol",
"Maintain healthy diet"
],

"Hepatitis D": [
"Consult a healthcare provider",
"Avoid alcohol",
"Follow prescribed medication"
],

"Hepatitis E": [
"Drink clean water",
"Maintain hygiene",
"Rest adequately"
],

"Tuberculosis": [
"Complete full antibiotic course",
"Eat nutritious food",
"Avoid close contact with others during treatment"
],

"Alcoholic hepatitis": [
"Stop alcohol consumption",
"Consult a liver specialist",
"Follow a healthy diet"
],

"Common Cold": [
"Drink warm fluids",
"Get adequate rest",
"Use steam inhalation"
],

"Pneumonia": [
"Take prescribed antibiotics",
"Rest properly",
"Seek medical attention"
],

"Impetigo": [
"Keep skin clean",
"Avoid touching infected area",
"Use prescribed antibiotics"
],

"Urinary tract infection": [
"Drink plenty of water",
"Maintain hygiene",
"Consult doctor for antibiotics"
],

"Psoriasis": [
"Keep skin moisturized",
"Avoid stress",
"Consult dermatologist"
],

"Acne": [
"Wash face regularly",
"Avoid oily foods",
"Use dermatologist-recommended creams"
],

"Arthritis": [
"Exercise regularly",
"Maintain healthy weight",
"Consult doctor for pain management"
],

"Osteoarthritis": [
"Do low-impact exercises",
"Maintain healthy weight",
"Consult physiotherapist"
],

"Hypoglycemia": [
"Consume quick sugar like juice",
"Monitor blood sugar levels",
"Eat regular meals"
],

"Hypothyroidism": [
"Take prescribed thyroid medication",
"Exercise regularly",
"Eat iodine-rich foods"
],

"Varicose veins": [
"Avoid standing for long periods",
"Exercise regularly",
"Elevate legs when resting"
],

"Heart attack": [
"Seek immediate emergency medical care",
"Maintain heart-healthy diet",
"Avoid smoking and alcohol"
]

}

# Show available symptoms
symptoms = list(X.columns)

print("Available symptoms example:")
print(", ".join(symptoms[:15]))  # show first few symptoms

# User input
user_symptoms = input("\nEnter symptoms separated by comma: ").lower().split(",")

# Create input vector
input_data = [0] * len(symptoms)

for symptom in user_symptoms:
    symptom = symptom.strip()
    if symptom in symptoms:
        index = symptoms.index(symptom)
        input_data[index] = 1

# Predict disease
prediction = model.predict([input_data])

print("\nPredicted Disease:", prediction[0])
disease = prediction[0]

if disease in suggestions:
    print("\nHealth Suggestions:")
    for tip in suggestions[disease]:
        print("-", tip)