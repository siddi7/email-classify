# api.py - API definitions and handlers

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from models import predict_category
from utils import mask_pii, restore_pii
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Email Classification API",
    description="API for classifying emails and masking PII",
    version="1.0.0"
)

class EmailRequest(BaseModel):
    email: str

@app.post("/classify")
async def classify_email(request: EmailRequest):
    """
    Classify an email and mask PII
    
    Args:
        request: The email request containing the email text
        
    Returns:
        JSON response with classification and masked PII
    """
    try:
        email_body = request.email
        
        # Log received request (without PII)
        logger.info(f"Received email classification request (length: {len(email_body)} characters)")
        
        # Step 1: Mask PII
        masked_email, entities = mask_pii(email_body)
        
        # Step 2: Classify email
        category = predict_category(masked_email)
        
        # Format entities as required by API spec
        formatted_entities = []
        for entity in entities:
            formatted_entities.append({
                "position": [entity["start"], entity["end"]],
                "classification": entity["entity_type"],
                "entity": entity["original_text"]
            })
        
        # Prepare response
        response = {
            "input_email_body": email_body,
            "list_of_masked_entities": formatted_entities,
            "masked_email": masked_email,
            "category_of_the_email": category
        }
        
        # Log successful response
        logger.info(f"Email classified as '{category}' with {len(formatted_entities)} masked entities")
        
        return response
    
    except Exception as e:
        # Log error
        logger.error(f"Error processing request: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "ok"}