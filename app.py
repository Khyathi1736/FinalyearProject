from flask import Flask, render_template, request
import os
import base64
from PIL import Image
from io import BytesIO
import time

# Ensure this file is in your directory
from model_utils import predict_image

app = Flask(__name__)

# Create folder for saving images
UPLOAD_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_combined', methods=['POST'])
def predict_combined():
    filepath = None

    # Case 1: Camera Capture (Hidden Input)
    if 'image_data' in request.form and request.form['image_data'].strip() != '':
        image_data = request.form['image_data']
        
        # Remove base64 header
        if "base64," in image_data:
            image_data = image_data.split("base64,")[1]

        # Decode base64 → image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
        filepath = os.path.join(UPLOAD_FOLDER, "captured.png")
        image.save(filepath)

    # Case 2: File Upload
    elif 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        filepath = os.path.join(UPLOAD_FOLDER, "uploaded.png")
        file.save(filepath)

    else:
        return render_template('index.html', error="Please upload or capture an image first.")

    # Run prediction
    result = predict_image(filepath)

    # We add a timestamp to the image path to stop the browser from caching old images!
    cache_buster_path = f"{filepath}?t={int(time.time())}"

    return render_template('index.html', result=result, image_path=cache_buster_path)

if __name__ == '__main__':
    app.run(debug=True)