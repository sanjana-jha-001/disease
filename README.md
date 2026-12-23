# 🌿 Krishi Netra — AI Crop Disease Detection System

![SIH 2025](https://img.shields.io/badge/SIH_2025-National_Winner-FF6F00?style=flat-square)
![Status](https://img.shields.io/badge/Deployment-Not_Deployed-lightgrey?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras_CNN-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web_App-000000?style=flat-square&logo=flask&logoColor=white)

An end-to-end deep learning web application that detects plant leaf diseases from images in real time. Part of **Krishi Netra**, a **National Winning project at Smart India Hackathon (SIH) 2025**.

## What It Does
Upload a photo of a plant leaf to get an instant AI-powered disease prediction with confidence score (~75–80% accuracy on the PlantVillage dataset).

| Class | Description |
|---|---|
| `Pepper Bell — Healthy` | Healthy pepper bell leaf |
| `Potato — Early Blight` | *Alternaria solani* fungal infection |
| `Potato — Late Blight` | *Phytophthora infestans* infection |
| `Potato — Healthy` | Healthy potato leaf |

## Files
- `main.py` — Flask web server and inference pipeline (`256×256` preprocessing).
- `model_files/krishi_neta_disease_predictor1.keras` — Trained TensorFlow/Keras CNN model.
- `templates/` — Upload and prediction result HTML templates.
- `disease.ipynb` — Model training notebook.
- `requirements.txt` — Python dependencies.

## Run Locally
```bash
pip install -r requirements.txt
python main.py
```
Then open `http://localhost:5000`.

## Krishi Netra Ecosystem
| Component | Repo | Description |
|---|---|---|
| 🤖 AI Chatbot | [krishinetrabot](https://github.com/sanjana-jha-001/krishinetrabot) | Gemini-powered agricultural assistant |
| 📊 Quality Predictor | [quality_prediction](https://github.com/sanjana-jha-001/quality_prediction) | ML-based produce quality grade prediction |
| 🌾 Price Predictor | [flask-apo-deploy](https://github.com/sanjana-jha-001/flask-apo-deploy) | Agricultural commodity price prediction API |

## Deployment Status
**Not deployed** (local Flask + TensorFlow app).
