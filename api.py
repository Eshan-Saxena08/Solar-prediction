

from flask import Flask, request, jsonify
import pickle
import numpy as np

#Load the Trained Model

# Flask creates a web server application
# __name__ tells Flask where the app is defined
app = Flask(__name__)

# pickle.load reads the model we saved in task1
# "rb" = read binary (model files are binary, not text)
# If model.pkl doesn't exist, run task1 first
try:
    model = pickle.load(open("model.pkl", "rb"))
    print("Model loaded successfully.")
except FileNotFoundError:
    print("ERROR: model.pkl not found. Run task1_solar_prediction.py first.")
    exit()


#  Define the /predict Endpoint

# @app.route tells Flask: "when someone visits /predict with POST method, run this function"
# POST = sending data to the server (vs GET = just reading from server)
@app.route("/predict", methods=["GET", "POST"])
def predict():
    # Handle GET request (browser)
    if request.method == "GET":
        return {"message": "Use POST with JSON data"}

    # Handle POST request
    data = request.json

    try:
        temp = data.get("temp")
        irr = data.get("irradiance")
        cloud = data.get("cloud")

        # validation
        if temp is None or irr is None or cloud is None:
            return jsonify({"error": "Missing input"}), 400

        result = model.predict([[temp, irr, cloud]])

        return jsonify({"prediction": round(float(result[0]), 2)})

    except Exception as e:
        return jsonify({"error": "Invalid input", "detail": str(e)}), 400
    
    #fallback
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found. Use POST /predict"}), 404
 

#Run the Server

 
print("""
Scaling for 10,000 users:
- Replace app.run() with gunicorn: gunicorn -w 4 task3_deployment:app
- 4 workers handle requests in parallel (one per CPU core)
- Add Nginx as a load balancer in front of gunicorn
- Cache repeated predictions in Redis (same inputs → same result)
- Use Docker + cloud hosting to scale horizontally
""")

if __name__ == "__main__":
    # debug=True: shows detailed errors + auto-reloads on code change
    app.run(debug=True)