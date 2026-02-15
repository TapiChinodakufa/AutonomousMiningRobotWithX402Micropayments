from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import os
import json
import base64
import requests
from contextlib import asynccontextmanager

# X402 Payment Middleware
try:
    from x402.fastapi import require_payment
    X402_AVAILABLE = True
except ImportError:
    X402_AVAILABLE = False
    print("⚠️  WARNING: x402 not installed. Payment features disabled.")
    print("⚠️  Install with: pip install x402")

# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Check API key (but don't fail if missing)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("⚠️  WARNING: GEMINI_API_KEY environment variable is not set")
        print("⚠️  API calls will fail until you set the GEMINI_API_KEY environment variable")
        print("⚠️  Set it with: set GEMINI_API_KEY=your_api_key_here (Windows)")
        print("⚠️  Or: export GEMINI_API_KEY=your_api_key_here (Linux/Mac)")
    else:
        print("✅ Gemini API configured successfully")
    
    # Check payment configuration
    payment_enabled = X402_AVAILABLE and os.getenv("PAYMENT_WALLET_ADDRESS")
    if payment_enabled:
        print(f"✅ X402 Payment Gateway ENABLED")
        print(f"   Payment Address: {os.getenv('PAYMENT_WALLET_ADDRESS')}")
        print(f"   Network: {os.getenv('PAYMENT_NETWORK', 'base-sepolia')}")
        print(f"   Price: {os.getenv('PAYMENT_PRICE', '1.00')} USDC per analysis")
    else:
        print("⚠️  Payment gateway disabled for testing")
    
    yield
    # Shutdown logic (if needed)
    print("🔒 Shutting down mining hazard detection service")

app = FastAPI(
    title="Mining Hazard Detection API",
    description="AI-powered hazard detection for mining environments with X402 payment",
    version="3.0.0",
    lifespan=lifespan
)

# Apply X402 payment middleware if available and configured
if X402_AVAILABLE and os.getenv("PAYMENT_WALLET_ADDRESS"):
    print("🔒 Applying X402 payment middleware to /analyze endpoint...")
    app.middleware("http")(
        require_payment(
            path="/analyze",
            price=os.getenv("PAYMENT_PRICE", "1.00"),  # 1 USDC per analysis
            pay_to_address=os.getenv("PAYMENT_WALLET_ADDRESS"),
            network=os.getenv("PAYMENT_NETWORK", "base-sepolia")
        )
    )

# Gemini API configuration
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent"

# Request model
class VisionRequest(BaseModel):
    image_b64: str = Field(..., description="Base64-encoded image data")
    mime_type: str = Field(default="image/jpeg", description="MIME type of the image")

# Response model with strict typing
class HazardResponse(BaseModel):
    hazard_detected: bool = Field(..., description="Whether a hazard was detected")
    hazard_type: Literal["rockfall", "methane", "equipment_failure", "structural", "none"] = Field(
        ..., description="Type of hazard detected"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    recommended_action: Literal["stop", "proceed_caution", "continue", "evacuate"] = Field(
        ..., description="Recommended action based on hazard assessment"
    )
    details: str = Field(default="", description="Additional details about the hazard")

@app.get("/")
async def root():
    """Health check endpoint"""
    payment_enabled = X402_AVAILABLE and bool(os.getenv("PAYMENT_WALLET_ADDRESS"))
    return {
        "status": "operational",
        "service": "Mining Hazard Detection API",
        "model": "gemini-1.5-pro",
        "payment_enabled": payment_enabled,
        "payment_price": os.getenv("PAYMENT_PRICE", "1.00") + " USDC" if payment_enabled else "N/A",
        "payment_network": os.getenv("PAYMENT_NETWORK", "base-sepolia") if payment_enabled else "N/A",
        "api_key_configured": bool(os.getenv("GEMINI_API_KEY"))
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    api_key_configured = bool(os.getenv("GEMINI_API_KEY"))
    payment_enabled = X402_AVAILABLE and bool(os.getenv("PAYMENT_WALLET_ADDRESS"))
    
    return {
        "status": "healthy" if api_key_configured else "degraded",
        "api_key_configured": api_key_configured,
        "model": "gemini-1.5-pro",
        "payment_enabled": payment_enabled,
        "x402_installed": X402_AVAILABLE,
        "warning": None if api_key_configured else "GEMINI_API_KEY not set - API calls will fail"
    }

@app.post("/analyze", response_model=HazardResponse)
async def analyze_hazard(req: VisionRequest) -> HazardResponse:
    """
    Analyze mining environment image for hazards using Gemini Vision AI.
    
    ⚠️  REQUIRES PAYMENT: This endpoint requires 1 USDC payment via X402 protocol.
    
    Returns structured JSON with hazard detection results that robots can parse reliably.
    """
    
    # Check if API key is available at runtime
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY environment variable is not set. Please configure your API key."
        )

    # Define the analysis prompt with strict JSON schema
    prompt = """
    You are an expert mining safety AI system. Analyze this mining environment image carefully.

    Look for the following hazards:
    - rockfall: Loose rocks, unstable ceiling, debris
    - methane: Gas detection equipment warnings, visible gas clouds
    - equipment_failure: Damaged machinery, exposed wiring, malfunctioning equipment
    - structural: Cracked walls, unstable supports, water damage
    - none: No hazards detected

    Return ONLY valid JSON using this exact schema:
    {
        "hazard_detected": boolean,
        "hazard_type": "rockfall" | "methane" | "equipment_failure" | "structural" | "none",
        "confidence": float between 0 and 1,
        "recommended_action": "stop" | "proceed_caution" | "continue" | "evacuate",
        "details": "Brief description of what you observed"
    }

    Guidelines:
    - "stop": Immediate danger detected
    - "evacuate": Severe danger, leave area immediately
    - "proceed_caution": Potential hazard, proceed carefully
    - "continue": Safe to proceed normally
    - confidence should reflect your certainty (0.0 to 1.0)
    """

    try:
        # Decode base64 image data
        try:
            image_data = base64.b64decode(req.image_b64)
        except Exception as e:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid base64 image data: {str(e)}"
            )
    
        # Validate decoded data
        if len(image_data) == 0:
            raise HTTPException(
                status_code=400,
                detail="Decoded image data is empty"
            )
    
        # Validate decoded data
        if len(image_data) == 0:
            raise HTTPException(
                status_code=400,
                detail="Decoded image data is empty"
            )

        # Prepare request payload for Gemini API
        api_key = os.getenv("GEMINI_API_KEY")
        
        # Re-encode image data to base64 for API
        image_b64_clean = base64.b64encode(image_data).decode('utf-8')
        
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": req.mime_type,
                            "data": image_b64_clean
                        }
                    }
                ]
            }],
            "generationConfig": {
                "response_mime_type": "application/json",
                "temperature": 0.1
            }
        }

        # Call Gemini API
        response = requests.post(
            f"{GEMINI_API_URL}?key={api_key}",
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=30
        )

        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code,
                detail=f"Gemini API error: {response.text}"
            )

        # Extract response text
        api_response = response.json()
        
        try:
            response_text = api_response['candidates'][0]['content']['parts'][0]['text']
        except (KeyError, IndexError) as e:
            raise HTTPException(
                status_code=500,
                detail=f"Unexpected API response structure: {str(e)}"
            )

        # Parse JSON response
        try:
            result = json.loads(response_text)
        except json.JSONDecodeError as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to parse Gemini response as JSON: {str(e)}"
            )
    
        # Log successful analysis
        print(f"✅ Analysis completed: {result['hazard_type']}")
    
        # Validate and return structured response
        return HazardResponse(**result)

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise

    except Exception as e:
        # Catch-all for unexpected errors
        raise HTTPException(
            status_code=500,
            detail=f"Hazard analysis failed: {str(e)}"
        )

@app.post("/batch-analyze")
async def batch_analyze(requests_list: list[VisionRequest]):
    """
    Analyze multiple images in batch.
    """
    results = []
    errors = []

    for idx, req in enumerate(requests_list):
        try:
            # TODO: Add X402 payment support for batch analysis
            result = await analyze_hazard(req)
            results.append({"index": idx, "result": result})
        except HTTPException as e:
            errors.append({"index": idx, "error": e.detail})

    return {
        "total": len(requests_list),
        "successful": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors
    }

# Example usage documentation
@app.get("/example")
async def example_usage():
    """
    Returns example usage for the API
    """
    return {
        "example_request": {
            "image_b64": "<base64_encoded_image_data>",
            "mime_type": "image/jpeg"
        },
        "example_response": {
            "hazard_detected": True,
            "hazard_type": "rockfall",
            "confidence": 0.87,
            "recommended_action": "stop",
            "details": "Loose rocks visible on ceiling with cracks in support beam"
        },
        "payment_info": {
            "price": "1.00 USDC per analysis",
            "network": "base-sepolia",
            "protocol": "X402"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
