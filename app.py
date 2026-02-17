from flask import Flask, request, jsonify, session, abort, render_template, redirect
from flask_cors import CORS
import os
import cv2
from ultralytics import YOLO
from werkzeug.utils import secure_filename

from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import traceback
from werkzeug.exceptions import HTTPException

# ---------------------------------------------------
# APP SETUP
# ---------------------------------------------------
app = Flask(__name__)
app.secret_key = "change-this-secret-key"
CORS(app)

# ---------------------------------------------------
# DATABASE
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE_DIR, "cavai.db")

app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{db_path}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ---------------------------------------------------
# ERROR HANDLER
# ---------------------------------------------------
@app.errorhandler(Exception)
def handle_all_exceptions(e):
    if isinstance(e, HTTPException):
        return jsonify({"success": False, "message": e.description}), e.code
    traceback.print_exc()
    return jsonify({"success": False, "message": "Server error"}), 500

# ---------------------------------------------------
# MODELS
# ---------------------------------------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120))
    email = db.Column(db.String(200), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), default="user")  # user / doctor

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)


class Consultation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    doctor_id = db.Column(db.Integer, nullable=False)
    patient_name = db.Column(db.String(120))
    image_type = db.Column(db.String(20))
    original_image = db.Column(db.String(300))
    result_image = db.Column(db.String(300))

with app.app_context():
    db.create_all()

# ---------------------------------------------------
# YOLO MODELS
# ---------------------------------------------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = YOLO("model/best1.pt") if os.path.exists("model/best1.pt") else None
xray_model = YOLO("model/best (2).pt") if os.path.exists("model/best (2).pt") else None

# ---------------------------------------------------
# AUTH HELPERS
# ---------------------------------------------------
def doctor_required():
    if "user_id" not in session or session.get("role") != "doctor":
        abort(403)

# ---------------------------------------------------
# PAGE ROUTES
# ---------------------------------------------------
@app.route("/")
@app.route("/login")
def login_page():
    return render_template("login.html")

@app.route("/register")
def register_page():
    return render_template("register.html")

@app.route("/index")
def user_index():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("index.html")


@app.route("/doctor/dashboard")
def doctor_dashboard():
    doctor_required()
    return render_template("doctor/dashboard.html")

@app.route("/doctor/add")
def doctor_add():
    doctor_required()
    return render_template("doctor/add_consultation.html")

# ---------------------------------------------------
# AUTH API
# ---------------------------------------------------
@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.form
    email = data.get("email", "").lower()
    password = data.get("password")
    name = data.get("name", "")
    role = data.get("role", "user")

    if not email or not password:
        return jsonify({"success": False, "message": "Missing fields"}), 400

    if User.query.filter_by(email=email).first():
        return jsonify({"success": False, "message": "Email exists"}), 400

    user = User(name=name, email=email, role=role)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()

    return jsonify({"success": True})


@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.form

    email = data.get("email", "").lower()
    password = data.get("password", "")

    user = User.query.filter_by(email=email).first()

    if not user or not user.check_password(password):
        return jsonify({"success": False, "message": "Invalid credentials"}), 401

    session["user_id"] = user.id
    session["role"] = user.role
    session["name"] = user.name

    redirect = "/doctor/dashboard" if user.role == "doctor" else "/index"
    return jsonify({"success": True, "redirect": redirect})


@app.route("/logout")
def logout():
    session.clear()
    return render_template("login.html")

# ---------------------------------------------------
# DOCTOR CONSULT
# ---------------------------------------------------
@app.route("/doctor/consult", methods=["POST"])
def doctor_consult():
    doctor_required()
    doctor_id = session["user_id"]

    patient_name = request.form.get("patient_name")
    image_type = request.form.get("image_type")
    file = request.files.get("image")

    if not file:
        return jsonify({"status": "error", "error": "No image"}), 400

    filename = secure_filename(file.filename)
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    if image_type == "xray":
        results = xray_model.predict(path)
        prefix = "xray_"
    else:
        results = model.predict(path)
        prefix = "intraoral_"

    if results[0].boxes is None or len(results[0].boxes) == 0:
        return jsonify({"status": "error", "error": "Invalid image"}), 400

    out = prefix + filename
    cv2.imwrite(os.path.join(UPLOAD_FOLDER, out), results[0].plot())

    db.session.add(Consultation(
        doctor_id=doctor_id,
        patient_name=patient_name,
        image_type=image_type,
        original_image="uploads/" + filename,
        result_image="uploads/" + out
    ))
    db.session.commit()

    return jsonify({"status": "success"})

@app.route("/user/analyze", methods=["POST"])
def user_analyze():
    print("FILES:", request.files)
    print("FORM:", request.form)

    if "user_id" not in session:
        return jsonify({"success": False, "message": "Not logged in"}), 401

    file = request.files.get("image")
    image_type = request.form.get("image_type")

    if not file or not image_type:
        return jsonify({"success": False, "message": "Missing data"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # Choose model
    if image_type == "xray":
        if not xray_model:
            return jsonify({"success": False, "message": "X-ray model not loaded"}), 500
        results = xray_model.predict(filepath, conf=0.25)
        prefix = "xray_"
    else:
        if not model:
            return jsonify({"success": False, "message": "Intraoral model not loaded"}), 500
        results = model.predict(filepath, conf=0.25)
        prefix = "intraoral_"
    
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        if image_type == "xray":
            return jsonify({
            "success": False,
            "message": "This does not appear to be a dental X-ray image. Please upload a valid X-ray."
        }), 400
        else:
            return jsonify({
            "success": False,
            "message": "This does not appear to be an intraoral image. Please upload a valid intraoral image."
        }), 400


    annotated = results[0].plot()
    out_name = prefix + filename
    out_path = os.path.join(UPLOAD_FOLDER, out_name)
    cv2.imwrite(out_path, annotated)

    return jsonify({
        "success": True,
        "result_image": "/static/uploads/" + out_name
    })

# ---------------------------------------------------
# FETCH CONSULTATIONS (FOR DASHBOARD)
# ---------------------------------------------------
@app.route("/doctor/consultations")
def doctor_consultations():
    doctor_required()
    doctor_id = session["user_id"]

    consultations = Consultation.query.filter_by(
        doctor_id=doctor_id
    ).order_by(Consultation.id.desc()).all()

    return jsonify([{
        "patient_name": c.patient_name,
        "image_type": c.image_type,
        "original_image": "/static/" + c.original_image,
        "result_image": "/static/" + c.result_image
    } for c in consultations])

# ---------------------------------------------------
# RUN
# ---------------------------------------------------
print("REGISTERED ROUTES:")
for rule in app.url_map.iter_rules():
    print(rule)
print(app.url_map)

if __name__ == "__main__":
    app.run(debug=True)
    
