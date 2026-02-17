from flask import Flask, request, jsonify, url_for
from flask_cors import CORS
import os
import cv2
from ultralytics import YOLO
from werkzeug.utils import secure_filename

# Auth + Database
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from flask_jwt_extended import (
    JWTManager, create_access_token, jwt_required, get_jwt_identity
)
from datetime import timedelta
import traceback

# ---------------------------------------------------
# 1) CREATE ONE FLASK APP
# ---------------------------------------------------
app = Flask(__name__)

# Allow CORS for development (adjust origins in production)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

# ---------------------------------------------------
# 2) DATABASE + JWT CONFIG
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE_DIR, "cavai.db")

app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_path}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["JWT_SECRET_KEY"] = "super-secret-key-change-this"
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(days=1)

db = SQLAlchemy(app)
jwt = JWTManager(app)

# ---------------------------------------------------
# 3) GLOBAL ERROR HANDLER (always return JSON)
# ---------------------------------------------------
from werkzeug.exceptions import HTTPException
@app.errorhandler(Exception)
def handle_all_exceptions(e):
    # If it's an HTTPException, pass its code & description
    if isinstance(e, HTTPException):
        return jsonify({"success": False, "message": e.description}), e.code
    # Otherwise return JSON with the error string and server stack trace printed
    traceback.print_exc()
    return jsonify({"success": False, "message": "Internal server error", "detail": str(e)}), 500

# ---------------------------------------------------
# 4) USER MODEL
# ---------------------------------------------------
class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120))
    email = db.Column(db.String(200), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), default="patient")
    created_at = db.Column(db.DateTime, server_default=db.func.now())

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)

# ---------------------------------------------------
# 5) CREATE DATABASE TABLES
# ---------------------------------------------------
with app.app_context():
    db.create_all()

# ---------------------------------------------------
# 6) YOLO MODEL SETUP (safe: non-fatal if missing)
# ---------------------------------------------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Path to model file - change name if needed
MODEL_PATH = os.path.join("model", "best 1.pt")  # adjust to your file

model = None
try:
    if os.path.isfile(MODEL_PATH):
        model = YOLO(MODEL_PATH)
        app.logger.info(f"Loaded YOLO model from {MODEL_PATH}")
    else:
        app.logger.warning(f"YOLO model not found at {MODEL_PATH}. Model-related routes will return an informative error.")
except Exception as e:
    app.logger.exception("Failed to load YOLO model; continuing without it.")
    model = None

# ---------------------------------------------------
# 7) BASE ROUTE
# ---------------------------------------------------
@app.route("/")
def home():
    return jsonify({"status": "ok", "message": "Flask backend running!"})

# ---------------------------------------------------
# 8) YOLO PREDICT ROUTE
# ---------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"status": "error", "error": "Model not loaded on server"}), 503

    if "image" not in request.files:
        return jsonify({"status": "error", "error": "No image uploaded"}), 400

    file = request.files["image"]

    # Safe filename
    filename = secure_filename(file.filename)
    if filename == "":
        return jsonify({"status": "error", "error": "Invalid filename"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    app.logger.info(f"Image saved at: {filepath}")

    # Predict with YOLO
    try:
        results = model.predict(filepath, conf=0.1)
        annotated = results[0].plot()

        annotated_name = "annotated_" + filename
        annotated_path = os.path.join(UPLOAD_FOLDER, annotated_name)

        saved = cv2.imwrite(annotated_path, annotated)
        if not saved:
            app.logger.warning("cv2.imwrite returned False when saving annotated image")

        result_url = url_for("static", filename="uploads/" + annotated_name, _external=True)

        return jsonify({"status": "success", "result_image": result_url})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "error": str(e)}), 500

# ---------------------------------------------------
# 9) REGISTER ROUTE (accept JSON OR form)
# ---------------------------------------------------
@app.route("/api/register", methods=["POST"])
def api_register():
    # Accept JSON or form-encoded data
    data = request.get_json(silent=True) or request.form or {}

    name = data.get("name") or ""
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not password:
        return jsonify({"success": False, "message": "Email and password required"}), 400

    if User.query.filter_by(email=email).first():
        return jsonify({"success": False, "message": "Email already registered"}), 400

    user = User(name=name, email=email)
    user.set_password(password)

    db.session.add(user)
    db.session.commit()

    return jsonify({"success": True, "message": "User registered successfully"}), 201

# ---------------------------------------------------
# 10) LOGIN ROUTE (accept JSON OR form)
# ---------------------------------------------------
@app.route("/api/login", methods=["POST", "OPTIONS"])
def api_login():
    # Allow OPTIONS preflight through; if method is OPTIONS, return early
    if request.method == "OPTIONS":
        return jsonify({"success": True}), 200

    data = request.get_json(silent=True) or request.form or {}

    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not password:
        return jsonify({"success": False, "message": "Missing email or password"}), 400

    user = User.query.filter_by(email=email).first()

    if not user or not user.check_password(password):
        return jsonify({"success": False, "message": "Invalid credentials"}), 401

    # Generate JWT token
    token = create_access_token(identity=user.id)

    return jsonify({
        "success": True,
        "token": token,
        "redirect": "/patient/dashboard"
    }), 200

# ---------------------------------------------------
# 11) PROTECTED PATIENT DASHBOARD
# ---------------------------------------------------
@app.route("/api/patient/dashboard", methods=["GET"])
@jwt_required()
def patient_dashboard():
    user_id = get_jwt_identity()
    user = User.query.get(user_id)
    return jsonify({"success": True, "message": f"Welcome {user.name or user.email}"}), 200


@app.route("/register", methods=["GET"])
def register_page():
    return app.send_static_file("register.html")   # looks inside static/

@app.route("/login", methods=["GET"])
def login_page():
    return app.send_static_file("login.html")

# ---------------------------------------------------
# RUN APP
# ---------------------------------------------------
if __name__ == "__main__":
    # Use 0.0.0.0 if you need external access; default is fine for local dev
    app.run(debug=True)
