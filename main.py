from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import os
import numpy as np
import tensorflow as tf
from PIL import Image


MODEL_PATH = 'model_files/krishi_neta_disease_predictor1.keras'
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}


CLASS_NAMES = ['Pepper__bell___healthy',
 'Potato___Early_blight',
 'Potato___Late_blight',
 'Potato___healthy']

IMAGE_SIZE = (256, 256) 

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True) 

# --- Model Loading ---
model = None
MODEL_LOADED = False

try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f" Successfully loaded model from {MODEL_PATH}")
    MODEL_LOADED = True
except Exception as e:
    print(f"Warning: Could not load model '{MODEL_PATH}")
    
    model = None



def allowed_file(filename):
  
    if '.' not in filename:
        return False

    file_parts = filename.rsplit('.', 1)
    file_extension = file_parts[1].lower() 
    
    if file_extension in ALLOWED_EXTENSIONS:
        return True
    else:
        return False


def predict_image(image_path):

    if MODEL_LOADED is False or model is None:
  
        return None, None, f"Model Not Found. Check '{MODEL_PATH}'."

    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize(IMAGE_SIZE)
        
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) 

        img_array = img_array / 255.0 

        
        predictions = model.predict(img_array)[0]
        predicted_class_index = np.argmax(predictions)
        confidence = np.max(predictions) * 100

        if predicted_class_index >= len(CLASS_NAMES):
            return None, None, 

        predicted_class_name = CLASS_NAMES[predicted_class_index]
        
        return predicted_class_name, confidence, None
    
    except Exception as e:
        return None, None, f"Error during image processing or prediction: {e}"

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload_file():
    
    if 'file' not in request.files:
        return render_template('result.html', error="No file part in the request.", prediction=None)
    
    file = request.files['file']
    
    if file.filename == '':
       return render_template('result.html', error="No selected file.", prediction=None)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        class_name, confidence, error = predict_image(file_path)
        
        os.remove(file_path) 

        if error:
            return render_template('result.html', error=error, prediction=None)
        
        return render_template('result.html',prediction=class_name,
        confidence=f"{confidence:.2f}%",
        error=None)
    else:
       return render_template('result.html', error="Invalid file type. Only PNG, JPG, JPEG are allowed.", prediction=None)

if __name__ == '__main__':
    app.run(debug=True)