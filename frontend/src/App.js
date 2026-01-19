import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [healthStatus, setHealthStatus] = useState(null);

  useEffect(() => {
    // Check API health on mount
    checkHealth();
  }, []);

  const checkHealth = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/health`);
      setHealthStatus(response.data);
    } catch (err) {
      setHealthStatus({ status: 'error', model_loaded: false });
    }
  };

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPrediction(null);
      setError(null);
      
      // Create preview
      const reader = new FileReader();
      reader.onloadend = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(file);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);
    setPrediction(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await axios.post(`${API_BASE_URL}/predict`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      setPrediction(response.data);
    } catch (err) {
      console.error('Prediction error:', err);
      const errorMessage = err.response?.data?.error || 
        err.message || 
        'Failed to make prediction. Please check if the backend is running and the model is loaded.';
      setError(errorMessage);
      
      // Show detailed error if model not found
      if (err.response?.data?.model_exists === false) {
        setError(`Model file not found at: ${err.response.data.model_path}. Please ensure the .keras model file is in the project root.`);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreview(null);
    setPrediction(null);
    setError(null);
  };

  const getClassDescription = (className) => {
    const descriptions = {
      'HGC': 'High-Grade Carcinoma',
      'LGC': 'Low-Grade Carcinoma',
      'NST': 'Non-Tumorous Tissue',
      'NTL': 'Normal Tissue'
    };
    return descriptions[className] || className;
  };

  const getClassColor = (className) => {
    const colors = {
      'HGC': '#ffffff',
      'LGC': '#e0e0e0',
      'NST': '#a0a0a0',
      'NTL': '#707070'
    };
    return colors[className] || '#ffffff';
  };

  return (
    <div className="App">
      <div className="container">
        <header className="header">
          <h1>Bladder Tissue Classification</h1>
          <p className="subtitle">
            Deep Learning Model for Endoscopic Bladder Tissue Analysis
          </p>
          {healthStatus && (
            <div className={`health-status ${healthStatus.model_loaded ? 'healthy' : (healthStatus.model_exists ? 'warning' : 'error')}`}>
              {healthStatus.model_loaded ? (
                <span>● Model Loaded</span>
              ) : healthStatus.model_exists ? (
                <span>○ Model File Found - Will load on first prediction</span>
              ) : (
                <span>○ Model File Not Found - Please add best_model_82approach.keras to project root</span>
              )}
            </div>
          )}
        </header>

        <div className="main-content">
          <div className="upload-section">
            <div className="upload-box">
              {!preview ? (
                <div className="upload-placeholder">
                  <div className="upload-icon">
                    <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                      <polyline points="17 8 12 3 7 8"></polyline>
                      <line x1="12" y1="3" x2="12" y2="15"></line>
                    </svg>
                  </div>
                  <p>Select an image to classify</p>
                  <label className="file-input-label" htmlFor="file-upload">
                    Choose File
                    <input
                      id="file-upload"
                      type="file"
                      accept="image/*"
                      onChange={handleFileSelect}
                      className="file-input"
                    />
                  </label>
                </div>
              ) : (
                <div className="preview-container">
                  <img src={preview} alt="Preview" className="preview-image" />
                  <button onClick={handleReset} className="reset-btn">
                    ×
                  </button>
                </div>
              )}
            </div>

            {selectedFile && (
              <button
                onClick={handlePredict}
                disabled={loading}
                className="predict-btn"
              >
                {loading ? 'Analyzing...' : 'Classify Image'}
              </button>
            )}
          </div>

          {error && (
            <div className="error-message">
              <strong>Error:</strong> {error}
            </div>
          )}

          {prediction && (
            <div className="prediction-section">
              <h2>Prediction Results</h2>
              <div className="prediction-card">
                <div className="predicted-class">
                  <div
                    className="class-badge"
                    style={{ backgroundColor: getClassColor(prediction.prediction) }}
                  >
                    {prediction.prediction}
                  </div>
                  <p className="class-description">
                    {getClassDescription(prediction.prediction)}
                  </p>
                  <p className="confidence">
                    Confidence: {(prediction.confidence * 100).toFixed(2)}%
                  </p>
                </div>

                <div className="probabilities">
                  <h3>All Class Probabilities</h3>
                  <div className="probability-bars">
                    {Object.entries(prediction.probabilities)
                      .sort((a, b) => b[1] - a[1])
                      .map(([className, prob]) => (
                        <div key={className} className="probability-item">
                          <div className="probability-header">
                            <span className="probability-label">
                              {className} - {getClassDescription(className)}
                            </span>
                            <span className="probability-value">
                              {(prob * 100).toFixed(2)}%
                            </span>
                          </div>
                          <div className="probability-bar-container">
                            <div
                              className="probability-bar"
                              style={{
                                width: `${prob * 100}%`,
                                backgroundColor: getClassColor(className),
                              }}
                            />
                          </div>
                        </div>
                      ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          <div className="info-section">
            <h3>About</h3>
            <p>
              This application uses a DenseNet121 deep learning model to classify
              endoscopic bladder tissue images into four categories:
            </p>
            <ul>
              <li><strong>HGC:</strong> High-Grade Carcinoma</li>
              <li><strong>LGC:</strong> Low-Grade Carcinoma</li>
              <li><strong>NST:</strong> Non-Tumorous Tissue</li>
              <li><strong>NTL:</strong> Normal Tissue</li>
            </ul>
            <p className="note">
              The model uses green channel extraction and CLAHE preprocessing
              for optimal performance.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
