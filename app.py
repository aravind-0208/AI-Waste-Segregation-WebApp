from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

with open("waste_model.pkl", "rb") as f:
    model, vectorizer = pickle.load(f)

disposal_map = {
    "Wet Waste": ("Compost bin", "Turns waste into natural fertilizer"),
    "Dry Recyclable": ("Recycling bin", "Saves natural resources"),
    "Dry Non-Recyclable": ("Municipal bin", "Reduces landfill problems"),
    "E-Waste": ("Authorized e-waste center", "Prevents toxic pollution"),
    "Hazardous": ("Hazardous waste facility", "Protects soil and water"),
    "Biomedical": ("Biomedical disposal bin", "Prevents disease spread"),
    "Glass": ("Glass recycling unit", "Prevents injuries and reuse glass"),
    "Textile Waste": ("Cloth recycling / donation", "Reduces textile waste"),
    "Green Waste": ("Composting / green bin", "Improves soil health")
}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = disposal = impact = None

    if request.method == "POST":
        # ✅ CLEAN USER INPUT
        item = request.form["waste"].strip().lower()

        X_test = vectorizer.transform([item])
        probs = model.predict_proba(X_test)[0]

        confidence = max(probs)
        predicted_class = model.classes_[probs.argmax()]

        # ✅ FIXED CONFIDENCE LOGIC
        if confidence < 0.15:
            prediction = "Unknown Waste"
            disposal = "Check local municipal guidelines"
            impact = "Correct disposal prevents environmental harm"
        else:
            prediction = predicted_class
            disposal, impact = disposal_map[prediction]

    return render_template(
        "index.html",
        prediction=prediction,
        disposal=disposal,
        impact=impact
    )

if __name__ == "__main__":
    app.run(debug=True)
