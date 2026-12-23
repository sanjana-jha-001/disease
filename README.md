# 🌿 Krishi Neta — AI Crop Disease Detection System

An end-to-end deep learning web application that detects plant leaf diseases from images in real time. Part of the **Krishi Neta AgriTech AI Platform**.

## What It Does
Upload a photo of a plant leaf to get an instant AI-powered disease prediction with confidence score.

Trained on the **PlantVillage dataset**, supporting 4 classes:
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

## Related Repositories
| Component | Repo | Description |
|---|---|---|
| 🤖 AI Chatbot | [krishinetrabot](https://github.com/sanjana-jha-001/krishinetrabot) | Gemini-powered agricultural assistant |
| 📊 Quality Predictor | [quality_prediction](https://github.com/sanjana-jha-001/quality_prediction) | ML-based produce quality prediction |

## Deployment Status
**Not deployed** (local Flask + TensorFlow app).
