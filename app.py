from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, session
import webbrowser
import pandas as pd
import pickle
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.secret_key = "student_secret"

dataset_path = BASE_DIR / "dataset.csv"
model_path = BASE_DIR / "models" / "student_model.pkl"


def _load_dataset() -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    if "Student_ID" in df.columns:
        df["Student_ID"] = df["Student_ID"].astype(str).str.strip()
    return df


users_df = _load_dataset()
_model = None
DATASET_COLUMNS = [
    "Student_ID",
    "student_Name",
    "Department",
    "Year",
    "Email",
    "Attendance",
    "Internal_Marks",
    "Study_Hours",
    "Result",
]


def _reload_dataset():
    global users_df
    users_df = _load_dataset()


def _save_dataset(df: pd.DataFrame):
    # Preserve a stable column order; include any extra columns at the end.
    cols = [c for c in DATASET_COLUMNS if c in df.columns] + [c for c in df.columns if c not in DATASET_COLUMNS]
    df.to_csv(dataset_path, index=False, columns=cols)


def _invalidate_model():
    global _model
    _model = None


def _train_and_save_model(df: pd.DataFrame):
    # Keep training logic local so the app can still start even if sklearn
    # isn't imported yet; requirements should include scikit-learn.
    from sklearn.ensemble import RandomForestClassifier

    clean = df.copy()
    for col in ["Attendance", "Internal_Marks", "Study_Hours"]:
        clean[col] = pd.to_numeric(clean.get(col), errors="coerce")

    clean = clean.dropna(subset=["Attendance", "Internal_Marks", "Study_Hours", "Result"])
    X = clean[["Attendance", "Internal_Marks", "Study_Hours"]]
    y = clean["Result"].astype(str)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    return model


def get_model():
    global _model
    if _model is not None:
        return _model

    dataset_mtime = dataset_path.stat().st_mtime if dataset_path.exists() else 0
    model_is_fresh = model_path.exists() and model_path.stat().st_mtime >= dataset_mtime

    if model_is_fresh:
        try:
            with open(model_path, "rb") as f:
                _model = pickle.load(f)
                return _model
        except Exception:
            # Corrupt/incompatible pickle: re-train from the current dataset.
            pass

    _model = _train_and_save_model(users_df)
    return _model


def _find_student_row(student_id: str):
    if not student_id:
        return None
    sid = str(student_id).strip().lower()
    if "Student_ID" not in users_df.columns:
        return None
    matches = users_df[users_df["Student_ID"].astype(str).str.strip().str.lower().eq(sid)]
    if matches.empty:
        return None
    return matches.iloc[0]


def _performance_summary(row: pd.Series):
    summary = []
    for col, label in [
        ("Attendance", "Attendance"),
        ("Internal_Marks", "Internal Marks"),
        ("Study_Hours", "Study Hours"),
    ]:
        if col in users_df.columns:
            series = pd.to_numeric(users_df[col], errors="coerce").dropna()
        else:
            series = pd.Series(dtype="float64")
        value = pd.to_numeric(row.get(col), errors="coerce")
        if pd.isna(value) or series.empty:
            summary.append({"label": label, "value": None, "percentile": None, "band": "N/A"})
            continue

        percentile = float((series <= float(value)).mean() * 100.0)
        if percentile < 34:
            band = "Low"
        elif percentile < 67:
            band = "Medium"
        else:
            band = "High"

        summary.append(
            {"label": label, "value": float(value), "percentile": round(percentile, 1), "band": band}
        )
    return summary


def _dataset_updated_at():
    try:
        ts = dataset_path.stat().st_mtime
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return "Unknown"


def compute_insights(df: pd.DataFrame, include_rankings: bool = False):
    clean = df.copy()
    clean = clean.where(pd.notna(clean), "")

    def _num(col):
        if col not in clean.columns:
            return pd.Series(dtype="float64")
        return pd.to_numeric(clean[col], errors="coerce")

    total = int(len(clean))
    result_upper = clean.get("Result", pd.Series(dtype=str)).astype(str).str.upper()
    pass_count = int((result_upper == "PASS").sum())
    fail_count = int((result_upper == "FAIL").sum())
    labeled = max(pass_count + fail_count, 1)

    attendance = _num("Attendance")
    internal_marks = _num("Internal_Marks")
    study_hours = _num("Study_Hours")

    insights = {
        "total_students": total,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_rate": round(pass_count * 100.0 / labeled, 1),
        "avg_attendance": None if attendance.dropna().empty else round(float(attendance.mean()), 1),
        "avg_internal": None if internal_marks.dropna().empty else round(float(internal_marks.mean()), 1),
        "avg_hours": None if study_hours.dropna().empty else round(float(study_hours.mean()), 1),
        "missing_email": int((clean.get("Email", pd.Series(dtype=str)).astype(str).str.strip() == "").sum()),
        "updated_at": _dataset_updated_at(),
        "dept_rows": [],
        "year_rows": [],
        "top_performers": [],
        "at_risk": [],
    }

    if "Department" in clean.columns and total:
        dept_series = clean["Department"].astype(str).str.strip()
        dept_series = dept_series.replace("", "Unknown")
        grp = clean.groupby(dept_series, dropna=False)
        dept_rows = []
        for dept, g in grp:
            g_res = g.get("Result", pd.Series(dtype=str)).astype(str).str.upper()
            p = int((g_res == "PASS").sum())
            f = int((g_res == "FAIL").sum())
            denom = max(p + f, 1)
            dept_rows.append({"name": str(dept), "count": int(len(g)), "pass_rate": round(p * 100.0 / denom, 1)})
        insights["dept_rows"] = sorted(dept_rows, key=lambda r: (-r["count"], r["name"]))

    if "Year" in clean.columns and total:
        year = pd.to_numeric(clean["Year"], errors="coerce").dropna().astype(int)
        if not year.empty:
            yr_df = clean.loc[year.index].copy()
            yr_df["_Year"] = year
            grp = yr_df.groupby("_Year")
            year_rows = []
            for y, g in grp:
                g_res = g.get("Result", pd.Series(dtype=str)).astype(str).str.upper()
                p = int((g_res == "PASS").sum())
                f = int((g_res == "FAIL").sum())
                denom = max(p + f, 1)
                year_rows.append({"year": int(y), "count": int(len(g)), "pass_rate": round(p * 100.0 / denom, 1)})
            insights["year_rows"] = sorted(year_rows, key=lambda r: r["year"])

    if include_rankings and total:
        if "Internal_Marks" in clean.columns and "Student_ID" in clean.columns:
            tmp = clean.copy()
            tmp["_Internal"] = pd.to_numeric(tmp["Internal_Marks"], errors="coerce")
            tmp = tmp.dropna(subset=["_Internal"]).sort_values("_Internal", ascending=False).head(5)
            insights["top_performers"] = [
                {
                    "Student_ID": str(r.get("Student_ID", "")).strip(),
                    "student_Name": str(r.get("student_Name", "")).strip(),
                    "Department": str(r.get("Department", "")).strip(),
                    "Internal_Marks": float(r.get("_Internal")),
                }
                for _, r in tmp.iterrows()
            ]

        try:
            model = get_model()
            if hasattr(model, "predict_proba"):
                needed = ["Attendance", "Internal_Marks", "Study_Hours"]
                if all(c in clean.columns for c in needed):
                    X = clean[needed].apply(pd.to_numeric, errors="coerce")
                    mask = X.notna().all(axis=1)
                    Xv = X.loc[mask]
                    if not Xv.empty:
                        proba = model.predict_proba(Xv)
                        classes = [str(c) for c in getattr(model, "classes_", [])]
                        if "PASS" in classes:
                            pass_idx = classes.index("PASS")
                            pass_p = pd.Series(proba[:, pass_idx], index=Xv.index)
                            worst = pass_p.sort_values(ascending=True).head(5)
                            rows = clean.loc[worst.index]
                            insights["at_risk"] = [
                                {
                                    "Student_ID": str(r.get("Student_ID", "")).strip(),
                                    "student_Name": str(r.get("student_Name", "")).strip(),
                                    "Department": str(r.get("Department", "")).strip(),
                                    "pass_probability": round(float(worst.loc[i]) * 100.0, 1),
                                }
                                for i, r in rows.iterrows()
                            ]
        except Exception:
            insights["at_risk"] = []

    return insights


@app.route("/")
def index():
    insights = compute_insights(users_df, include_rankings=False)
    return render_template("index.html", insights=insights)

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            return render_template("login.html", error="Username and password are required")

        if username.lower() == "admin@gmail.com" and password == "admin123":
            session["user"] = "Admin"
            session.pop("student_id", None)
            session.pop("email", None)
            return redirect(url_for("dashboard"))

        return render_template("login.html", error="Invalid admin credentials")

    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("dashboard.html", user=session["user"])


@app.route("/insights")
def insights():
    # Public, aggregated insights only. Student-level rankings are shown only to admin session.
    include_rankings = "user" in session
    insights_data = compute_insights(users_df, include_rankings=include_rankings)
    return render_template("insights.html", insights=insights_data, is_admin=include_rankings)

@app.route("/prediction", methods=["GET","POST"])
def prediction():

    if "user" not in session:
        return redirect(url_for("login"))

    result_record = None
    error = None
    student_id_value = request.args.get("student_id", "").strip() or session.get("student_id", "")

    if request.method == "POST":
        student_id_value = request.form.get("student_id", "").strip()
        row = _find_student_row(student_id_value)
        if row is None:
            error = "Student ID not found in dataset."
        else:
            attendance = pd.to_numeric(row.get("Attendance"), errors="coerce")
            internal_marks = pd.to_numeric(row.get("Internal_Marks"), errors="coerce")
            study_hours = pd.to_numeric(row.get("Study_Hours"), errors="coerce")

            if pd.isna(attendance) or pd.isna(internal_marks) or pd.isna(study_hours):
                error = "This student has missing numeric data (Attendance/Internal Marks/Study Hours) in the dataset."
            else:
                features = pd.DataFrame(
                    [[float(attendance), float(internal_marks), float(study_hours)]],
                    columns=["Attendance", "Internal_Marks", "Study_Hours"],
                )
                model = get_model()
                predicted_result = model.predict(features)[0]

                pass_probability = None
                try:
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(features)[0]
                        classes = [str(c) for c in getattr(model, "classes_", [])]
                        if "PASS" in classes:
                            pass_probability = float(proba[classes.index("PASS")])
                except Exception:
                    pass_probability = None

                result_record = {
                    "Student_ID": str(row.get("Student_ID", "")).strip(),
                    "student_Name": str(row.get("student_Name", "")).strip(),
                    "Department": str(row.get("Department", "")).strip(),
                    "Year": str(row.get("Year", "")).strip(),
                    "Email": "" if pd.isna(row.get("Email")) else str(row.get("Email", "")).strip(),
                    "Attendance": float(attendance),
                    "Internal_Marks": float(internal_marks),
                    "Study_Hours": float(study_hours),
                    "Actual_Result": "" if pd.isna(row.get("Result")) else str(row.get("Result", "")).strip(),
                    "Predicted_Result": str(predicted_result).strip(),
                    "PASS_Probability": pass_probability,
                    "Performance": _performance_summary(row),
                }

    return render_template(
        "prediction.html",
        result_record=result_record,
        error=error,
        student_id_value=student_id_value,
    )


@app.route("/students")
def students():
    if "user" not in session:
        return redirect(url_for("login"))

    q = request.args.get("q", "").strip().lower()
    df = users_df.copy()
    if q:
        sid = df.get("Student_ID", pd.Series(dtype=str)).astype(str).str.lower()
        name = df.get("student_Name", pd.Series(dtype=str)).astype(str).str.lower()
        dept = df.get("Department", pd.Series(dtype=str)).astype(str).str.lower()
        df = df[sid.str.contains(q) | name.str.contains(q) | dept.str.contains(q)]

    df = df.where(pd.notna(df), "")
    records = df.to_dict(orient="records")

    return render_template("students.html", records=records, q=request.args.get("q", ""))


@app.route("/students/add", methods=["GET", "POST"])
def add_student():
    if "user" not in session:
        return redirect(url_for("login"))

    error = None
    form = {
        "Student_ID": "",
        "student_Name": "",
        "Department": "",
        "Year": "",
        "Email": "",
        "Attendance": "",
        "Internal_Marks": "",
        "Study_Hours": "",
        "Result": "PASS",
    }

    if request.method == "POST":
        for k in list(form.keys()):
            form[k] = request.form.get(k, "").strip()

        sid = form["Student_ID"]
        if not sid:
            error = "Student ID is required."
        elif _find_student_row(sid) is not None:
            error = "Student ID already exists."
        else:
            try:
                year = int(form["Year"])
                attendance = float(form["Attendance"])
                internal_marks = float(form["Internal_Marks"])
                study_hours = float(form["Study_Hours"])
                result = form["Result"].upper()
                if year <= 0:
                    raise ValueError
                if result not in ["PASS", "FAIL"]:
                    raise ValueError
            except ValueError:
                error = "Please enter valid Year/Attendance/Internal Marks/Study Hours, and Result must be PASS or FAIL."

        if not error:
            df = users_df.copy()
            new_row = {
                "Student_ID": sid,
                "student_Name": form["student_Name"],
                "Department": form["Department"],
                "Year": year,
                "Email": form["Email"],
                "Attendance": attendance,
                "Internal_Marks": internal_marks,
                "Study_Hours": study_hours,
                "Result": result,
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            _save_dataset(df)
            _reload_dataset()
            _invalidate_model()
            return redirect(url_for("students"))

    return render_template("add_student.html", error=error, form=form)


@app.route("/students/delete/<student_id>", methods=["POST"])
def delete_student(student_id):
    if "user" not in session:
        return redirect(url_for("login"))

    sid = (student_id or "").strip()
    row = _find_student_row(sid)
    if row is None:
        return redirect(url_for("students"))

    df = users_df.copy()
    if "Student_ID" in df.columns:
        df = df[~df["Student_ID"].astype(str).str.strip().str.lower().eq(sid.lower())]
        _save_dataset(df)
        _reload_dataset()
        _invalidate_model()

    return redirect(url_for("students"))

@app.route("/logout")
def logout():
    session.pop("user", None)
    session.pop("student_id", None)
    session.pop("email", None)
    return redirect(url_for("index"))

if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:5000")  
    app.run(debug=True)
