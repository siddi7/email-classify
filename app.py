# app.py - Main application file

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any

from utils import mask_pii
from models import predict_category

app = FastAPI(title="Email Classification API")

class EmailRequest(BaseModel):
    email: str

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def homepage():
    return """
    <html>
      <head>
        <title>Email Classification</title>
      </head>
      <body style="font-family: sans-serif; padding: 2rem;">
        <h1>Email Classification Demo</h1>
        <p>Type or paste your email below, then click <strong>Classify</strong>.</p>
        <textarea id="email" rows="10" cols="80"
          placeholder="Enter email body here..."></textarea><br/><br/>
        <button onclick="classify()">Classify</button>
        <h2>Result</h2>
        <pre id="result" style="background:#f0f0f0;padding:1rem;"></pre>
        <script>
          async function classify() {
            const email = document.getElementById('email').value;
            const res = await fetch('/classify', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ email })
            });
            const data = await res.json();
            document.getElementById('result').textContent =
              JSON.stringify(data, null, 2);
          }
        </script>
      </body>
    </html>
    """

@app.post("/classify")
async def classify_email(request: EmailRequest):
    """
    Classifies an email into a category and masks PII
    """
    email_body = request.email

    # 1) Mask PII
    masked_email, entities = mask_pii(email_body)

    # 2) Classify
    category = predict_category(masked_email)

    # Format entities
    entity_list: List[Dict[str, Any]] = []
    for ent in entities:
        entity_list.append({
            "position": [ent["start"], ent["end"]],
            "classification": ent["entity_type"],
            "entity": ent["original_text"]
        })

    return {
        "input_email_body": email_body,
        "list_of_masked_entities": entity_list,
        "masked_email": masked_email,
        "category_of_the_email": category
    }

if __name__ == "__main__":
    import uvicorn
    # Passing app directly makes reload=True work smoothly on Windows
    uvicorn.run(app, host="0.0.0.0", port=7860, reload=True)
