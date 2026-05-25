from fastapi import FastAPI, UploadFile, File 
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os

from rag import create_vector_db, ask_question

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = create_vector_db(file_path)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok = True)

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global db
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    db = create_vector_db(file_path)

    return {"message": "PDF uploaded and processed successfully"}

@app.post("/ask")
async def ask(query: str):
    if db is None:
        return {"error": "No PDF Uploaded, Upload a PDF First!!"}

    answer = ask_question(db,query)
    return {"answer": answer}