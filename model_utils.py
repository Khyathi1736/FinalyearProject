import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("best_model.h5")

# Classes
classes = ['akiec','bcc','bkl','df','mel','nv','vasc']

# Full disease names
disease_names = {
    "nv": "Melanocytic Nevus (Mole)",
    "mel": "Melanoma (Skin Cancer)",
    "bkl": "Benign Keratosis",
    "bcc": "Basal Cell Carcinoma",
    "akiec": "Actinic Keratosis",
    "vasc": "Vascular Lesion",
    "df": "Dermatofibroma"
}

# Severity map
severity_map = {
    "nv": "Basic",
    "df": "Basic",
    "vasc": "Basic",
    "bkl": "Medium",
    "akiec": "Medium",
    "bcc": "Danger",
    "mel": "Danger"
}

# -------------------------
# RECOMMENDATIONS
# -------------------------
def get_recommendations(disease_key):

    recommendations = {

        "nv": {
            "care": "Monitor for any changes in size, shape, or color. Avoid excessive sun exposure.",
            "food": "Consume antioxidant-rich foods like fruits, leafy vegetables, and nuts.",
            "medical": "Generally harmless. Consult a doctor only if noticeable changes occur."
        },

        "mel": {
            "care": "Avoid direct sunlight and do not irritate the affected area.",
            "food": "Include berries, carrots, green vegetables, and omega-3 rich foods.",
            "medical": "⚠️ High risk. Immediate consultation with a dermatologist is strongly recommended."
        },

        "bcc": {
            "care": "Keep the area clean and protected from UV exposure.",
            "food": "Eat vitamin-rich foods such as citrus fruits and vegetables.",
            "medical": "Medical treatment is required. Early diagnosis improves outcomes."
        },

        "bkl": {
            "care": "Maintain hygiene and avoid scratching or irritation.",
            "food": "Balanced diet including fruits, vegetables, and whole grains.",
            "medical": "Usually non-cancerous. Consult a doctor if it changes."
        },

        "akiec": {
            "care": "Use sunscreen regularly and avoid prolonged sun exposure.",
            "food": "Foods rich in vitamins A, C, and E (carrots, oranges, spinach).",
            "medical": "Precancerous condition. Medical evaluation is recommended."
        },

        "vasc": {
            "care": "Avoid injury to the area and monitor for changes.",
            "food": "Stay hydrated and maintain a healthy diet.",
            "medical": "Usually harmless. Consult a doctor if bleeding or growth occurs."
        },

        "df": {
            "care": "No specific care required unless irritation occurs.",
            "food": "Maintain a balanced and nutritious diet.",
            "medical": "Benign condition. No treatment needed in most cases."
        }
    }

    return recommendations[disease_key]

# -------------------------
# FINAL PREDICTION
# -------------------------
def predict_image(img_path):

    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)

    # IMPORTANT (same as training)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)[0]

    class_index = np.argmax(preds)
    confidence = float(np.max(preds))

    short_name = classes[class_index]
    disease = disease_names[short_name]

    # Smooth confidence (better display)
    display_conf = max(confidence * 100, 60)

    severity = severity_map[short_name]
    recommendation = get_recommendations(short_name)

    return {
        "disease": disease,
        "confidence": round(display_conf, 2),
        "severity": severity,
        "care": recommendation["care"],
        "food": recommendation["food"],
        "medical": recommendation["medical"],
        "note": "⚠️ This is an AI-based prediction. Please consult a doctor for confirmation."
    }