# Endoscopic Bladder Tissue Classification

A web application for classifying endoscopic bladder tissue images into four categories using a DenseNet121 deep learning model.

## 🎯 Features

- **Image Classification**: Upload bladder tissue images and get instant predictions
- **Real-time Results**: View predictions with confidence scores and probability distributions
- **Modern UI**: Clean, minimalist black and white interface
- **RESTful API**: Backend API for image classification

## 📋 Classification Classes

- **HGC**: High-Grade Carcinoma
- **LGC**: Low-Grade Carcinoma
- **NST**: Non-Tumorous Tissue
- **NTL**: Normal Tissue

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- Node.js 14+
- npm or yarn

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/abdulhadi889/EndoscopicBladderTissue.git
   cd EndoscopicBladderTissue
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install frontend dependencies**
   ```bash
   cd frontend
   npm install
   ```

4. **Build the React frontend**
   ```bash
   npm run build
   cd ..
   ```

5. **Start the Flask server**
   ```bash
   python app.py
   ```

6. **Open your browser**
   Navigate to `http://localhost:5000`

## 📁 Project Structure

```
EndoscopicBladderTissue/
├── app.py                          # Flask backend API
├── best_model_82approach.keras     # Trained DenseNet121 model
├── requirements.txt                 # Python dependencies
├── frontend/
│   ├── src/                        # React source code
│   ├── public/                     # Public assets
│   └── build/                      # Built React app (generated)
└── uploads/                        # Temporary upload folder
```

## 🔌 API Endpoints

- `GET /api/health` - Check server and model status
- `POST /api/predict` - Upload image and get classification prediction
- `GET /api/classes` - Get available tissue classes

### Example API Usage

```bash
# Health check
curl http://localhost:5000/api/health

# Predict (using curl)
curl -X POST -F "file=@image.png" http://localhost:5000/api/predict
```

## 🧠 Model Details

- **Architecture**: DenseNet121 (Transfer Learning)
- **Input Size**: 224x224 pixels
- **Preprocessing**: Green channel extraction + CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **Framework**: TensorFlow/Keras

## 🛠️ Technologies

- **Backend**: Flask, TensorFlow, OpenCV, NumPy
- **Frontend**: React, Axios
- **Model**: DenseNet121

## 📝 Usage

1. Start the server: `python app.py`
2. Open `http://localhost:5000` in your browser
3. Click "Choose File" and select a bladder tissue image
4. Click "Classify Image" to get predictions
5. View the results with confidence scores and probability distributions

## 🔧 Development

### Frontend Development

```bash
cd frontend
npm start
```

Runs the React app in development mode on `http://localhost:3000`

### Backend Development

The Flask server runs in debug mode by default. Changes to `app.py` will automatically reload the server.

## 📄 License

This project is for educational and research purposes.

## 👤 Author

[Abdul Hadi](https://github.com/abdulhadi889)
