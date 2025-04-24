# Email Classification System with PII Masking

This project implements an email classification system for a company's support team. The system categorizes incoming support emails into predefined categories while ensuring that personal information (PII) is masked before processing.

## Features

- **PII Masking**: Detects and masks personal information including:
  - Full names
  - Email addresses
  - Phone numbers
  - Dates of birth
  - Aadhar card numbers
  - Credit/debit card numbers
  - CVV numbers
  - Card expiry dates

- **Email Classification**: Classifies emails into different support categories using either:
  - TF-IDF + Random Forest (default)
  - Transformer-based models (optional)

- **API Service**: Provides a RESTful API for processing emails, with:
  - PII masking and detection
  - Category classification
  - Standardized JSON response format

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/email-classification-system.git
   cd email-classification-system
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download SpaCy model:
   ```bash
   python -m spacy download en_core_web_sm
   ```

## Usage

### Training a Model

```bash
python app.py train --data path/to/training_data.csv --output ./models/my_classifier --model-type tfidf_rf
```

Options:
- `--data`: Path to CSV file containing training data
- `--output`: Path to save the trained model
- `--model-type`: Type of model to train (`tfidf_rf` or `transformer`)

### Processing a Single Email (CLI)

```bash
python app.py process --email "Your email text here" --model ./models/my_classifier
```

### Running the API Server

```bash
python app.py api --port 8000 --host 0.0.0.0 --model ./models/my_classifier
```

Or simply:

```bash
uvicorn api:app --reload
```

## API Endpoints

### POST /classify

Classifies an email and masks PII.

Request:
```json
{
  "email_body": "string containing the email"
}
```

Response:
```json
{
  "input_email_body": "string containing the email",
  "list_of_masked_entities": [
    {
      "position": [start_index, end_index],
      "classification": "entity_type",
      "entity": "original_entity_value"
    }
  ],
  "masked_email": "string containing the masked email",
  "category_of_the_email": "string containing the class"
}
```

### GET /health

Health check endpoint.

## Deployment to Hugging Face Spaces

1. Create a new Hugging Face Space:
   - Go to https://huggingface.co/spaces
   - Click "Create new Space"
   - Choose "Gradio" or "Spaces Docker" as your template
   - Connect your GitHub repository

2. Configure your Space:
   - Add your model files to the repository or use a separate model storage solution
   - Make sure your `requirements.txt` is included

3. Configure the Space to run the API:
   - Create a file named `app.py` in the root directory that imports and runs your API

Example `app.py` for Hugging Face:
```python
import os
from api import app
import uvicorn

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
```

## Project Structure

```
project/
├── app.py              # Main application entry point
├── api.py              # API endpoint definitions
├── models.py           # Classification model implementation
├── utils.py            # Utility functions (masking, demasking, etc.)
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## Testing

To test the system with example data:

```bash
# Download example data
curl -O https://example.com/email_data.csv

# Train a model
python app.py train --data email_data.csv --output ./models/test_model

# Start the API
python app.py api --model ./models/test_model
```

Then send a test request:

```bash
curl -X POST "http://localhost:8000/classify" \
  -H "Content-Type: application/json" \
  -d '{"email_body": "Hello, my name is John Doe. I am having trouble with my billing. My phone number is 555-123-4567."}'
```

## License

This project is proprietary and confidential. All rights reserved.