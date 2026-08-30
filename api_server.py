import base64
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File
import uvicorn
import tensorflow as tf
from PIL import Image
import numpy as np
import io

app = FastAPI(title="Trustlink ML Gateway")

# --- THE FIX ---
# This intercepts the model loading and deletes the problematic Colab setting
class SafeDense(tf.keras.layers.Dense):
    def __init__(self, **kwargs):
        kwargs.pop('quantization_config', None) # Delete the bad keyword
        super().__init__(**kwargs)              # Load the rest normally

print("Loading CNN Model...")
# Apply the fix using custom_objects
model = tf.keras.models.load_model(
    "trustlink_cifake_model.h5", 
    custom_objects={'Dense': SafeDense}
)
print("Model loaded successfully!")
# ---------------

class ImagePayload(BaseModel):
    image: str
    
@app.post("/verify-image")
async def verify_image(payload: ImagePayload):
    
    # 1. Decode the text back into pure image bytes!
    image_bytes = base64.b64decode(payload.image)
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    # 2. Resize to 32x32 pixels (Keep this exactly as you had it!)
    img = img.resize((32, 32))
    
    # 3. Resize to 32x32 pixels (exactly what the CIFAKE model expects!)
    img = img.resize((32, 32))

    # 4. Convert the image to a mathematical array and normalize (0 to 1)
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0) # Add a batch dimension

    # 5. Make the AI Prediction
    prediction = model.predict(img_array)
    score = float(prediction[0][0])
    
    # Our model: 1 = Real, 0 = Fake. Let's set a 50% threshold.
    return {"score": score, "is_real": score > 0.5}