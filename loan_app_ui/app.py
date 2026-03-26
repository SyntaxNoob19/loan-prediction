from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np

app = FastAPI()

# Mount static folder
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

model = joblib.load("models/loan_model.pkl")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict-ui", response_class=HTMLResponse)
def predict(request: Request,
            age: int = Form(...),
            income: float = Form(...),
            credit_score: int = Form(...)):

    input_data = np.array([[age, income, credit_score]])

    prediction = model.predict(input_data)[0]

    result = "Approved" if prediction == 1 else "Rejected"

    return templates.TemplateResponse(
        "index.html",
        {"request": request, "prediction": result}
    )
