import React, { useState } from 'react';
import axios from 'axios';
import { Activity, ShieldAlert, Database, MapPin, Cpu, RefreshCw, AlertTriangle, FileText } from 'lucide-react';

function App() {
  const [activeTab, setActiveTab] = useState('live');
  
  // Form State
  const [latitude, setLatitude] = useState('15.0');
  const [longitude, setLongitude] = useState('85.0');
  const [pressure, setPressure] = useState('990.0');
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  // History State
  const [history, setHistory] = useState([]);

  // Historical Preset Storm Data
  const historicalStorms = [
    { name: 'Super Cyclonic Storm Amphan (2020)', lat: 21.6, lon: 88.3, pressure: 920.0, class: 'Very Severe CS', advisory: 'Extreme disaster alert. Mandatory evacuation; emergency storm shelters activated.' },
    { name: 'Extremely Severe Cyclonic Storm Fani (2019)', lat: 19.8, lon: 85.8, pressure: 932.0, class: 'Very Severe CS', advisory: 'Extreme disaster alert. Mandatory evacuation; emergency storm shelters activated.' },
    { name: 'Very Severe Cyclonic Storm Biparjoy (2023)', lat: 22.5, lon: 68.1, pressure: 966.0, class: 'Severe CS', advisory: 'High alert. Evacuate low-lying coastal sectors; secure structural assets.' },
    { name: 'Cyclonic Storm Mandous (2022)', lat: 12.5, lon: 80.2, pressure: 990.0, class: 'Cyclonic Storm', advisory: 'Moderate alert. Suspend offshore operations; coastal areas prepare for wind surges.' }
  ];

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
    }
  };

  const handleMapClick = (latVal, lonVal) => {
    setLatitude(latVal);
    setLongitude(lonVal);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);

    const formData = new FormData();
    formData.append('latitude', latitude);
    formData.append('longitude', longitude);
    formData.append('pressure', pressure);
    if (selectedFile) {
      formData.append('image', selectedFile);
    }

    try {
      const response = await axios.post('http://127.0.0.1:5000/api/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      if (response.data.status === 'success') {
        const predData = response.data.prediction;
        setResult(predData);
        setHistory((prev) => [{ ...predData, timestamp: new Date().toLocaleTimeString() }, ...prev]);
      }
    } catch (err) {
      alert('Error connecting to backend API. Ensure Flask is running on port 5000.');
    } finally {
      setLoading(false);
    }
  };

  const loadPreset = (storm) => {
    setLatitude(storm.lat);
    setLongitude(storm.lon);
    setPressure(storm.pressure);
    setActiveTab('live');
  };

  return (
    <div className="dashboard-container">
      {/* Header */}
      <header className="header">
        <h1>CycloneEye AI</h1>
        <p>Real-Time Tropical Cyclone Intensity Estimation & Decision Support System</p>
      </header>

      {/* Navigation Tabs */}
      <nav className="tab-nav">
        <button className={`tab-btn ${activeTab === 'live' ? 'active' : ''}`} onClick={() => setActiveTab('live')}>
          <Activity size={18} /> Live Inference Engine
        </button>
        <button className={`tab-btn ${activeTab === 'archives' ? 'active' : ''}`} onClick={() => setActiveTab('archives')}>
          <Database size={18} /> Historical Cyclone Tracks
        </button>
        <button className={`tab-btn ${activeTab === 'diagnostics' ? 'active' : ''}`} onClick={() => setActiveTab('diagnostics')}>
          <Cpu size={18} /> Model Architecture & Performance
        </button>
      </nav>

      {/* TAB 1: LIVE INFERENCE */}
      {activeTab === 'live' && (
        <div className="main-grid">
          {/* Form Card */}
          <div className="card">
            <h2>Storm Metrics & Sensor Inputs</h2>
            <form onSubmit={handleSubmit}>
              <div className="form-group">
                <label>Latitude (°N)</label>
                <input type="number" step="0.01" value={latitude} onChange={(e) => setLatitude(e.target.value)} required />
              </div>

              <div className="form-group">
                <label>Longitude (°E)</label>
                <input type="number" step="0.01" value={longitude} onChange={(e) => setLongitude(e.target.value)} required />
              </div>

              {/* Ocean Quick Selector Grid */}
              <div className="map-quick-selector">
                <span className="quick-label"><MapPin size={14} /> Quick Ocean Coordinates:</span>
                <div className="chip-grid">
                  <button type="button" className="chip" onClick={() => handleMapClick('15.0', '85.0')}>Bay of Bengal (Central)</button>
                  <button type="button" className="chip" onClick={() => handleMapClick('19.0', '88.5')}>North Bay of Bengal</button>
                  <button type="button" className="chip" onClick={() => handleMapClick('14.5', '68.0')}>Arabian Sea (Central)</button>
                  <button type="button" className="chip" onClick={() => handleMapClick('20.5', '70.0')}>Gujarat Coastline</button>
                </div>
              </div>

              <div className="form-group" style={{ marginTop: '1rem' }}>
                <label>Central Pressure (hPa)</label>
                <input type="number" step="0.1" value={pressure} onChange={(e) => setPressure(e.target.value)} required />
              </div>

              <div className="form-group">
                <label>Satellite Imagery (Optional)</label>
                <input type="file" accept="image/*" onChange={handleFileChange} />
                {preview && <img src={preview} alt="Preview" className="preview-img" />}
              </div>

              <button type="submit" className="submit-btn" disabled={loading}>
                {loading ? <><RefreshCw className="spin" size={16} /> Running Neural Network...</> : 'Analyze Cyclone Metrics'}
              </button>
            </form>
          </div>

          {/* Results Card */}
          <div className="card">
            <h2>PyTorch Model Predictions</h2>
            {result ? (
              <div>
                <div className="result-badge">
                  <ShieldAlert size={20} style={{ marginRight: '8px' }} />
                  {result.intensity_class}
                </div>

                <div className="metric-row">
                  <span>Model Confidence</span>
                  <strong>{result.confidence_score}</strong>
                </div>
                <div className="metric-row">
                  <span>Coordinates</span>
                  <strong>{result.input_metrics.latitude}°N, {result.input_metrics.longitude}°E</strong>
                </div>
                <div className="metric-row">
                  <span>Central Pressure</span>
                  <strong>{result.input_metrics.pressure_hpa} hPa</strong>
                </div>

                <div className="advisory-box">
                  <strong style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <AlertTriangle size={18} color="#ef4444" /> Disaster Safety Advisory:
                  </strong>
                  <p style={{ margin: '0.5rem 0 0 0' }}>{result.safety_advisory}</p>
                </div>
              </div>
            ) : (
              <p style={{ color: 'var(--text-sub)' }}>
                Select ocean coordinates or enter parameters and click <strong>Analyze Cyclone Metrics</strong> to run inference.
              </p>
            )}

            {/* Session History Log */}
            {history.length > 0 && (
              <div style={{ marginTop: '2rem' }}>
                <h3 style={{ fontSize: '1rem', color: 'var(--accent-cyan)' }}>Session Analysis History</h3>
                <div className="history-list">
                  {history.map((item, idx) => (
                    <div key={idx} className="history-item">
                      <span>{item.timestamp} - {item.input_metrics.latitude}°N, {item.input_metrics.longitude}°E</span>
                      <strong style={{ color: 'var(--accent-cyan)' }}>{item.intensity_class} ({item.confidence_score})</strong>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2: HISTORICAL ARCHIVES */}
      {activeTab === 'archives' && (
        <div className="card">
          <h2>Historical Tropical Cyclone Records</h2>
          <p style={{ color: 'var(--text-sub)' }}>Select a landmark storm to auto-populate sensor metrics for validation:</p>
          
          <div className="archive-grid">
            {historicalStorms.map((storm, idx) => (
              <div key={idx} className="archive-card">
                <h3>{storm.name}</h3>
                <div className="metric-row"><span>Central Pressure:</span> <strong>{storm.pressure} hPa</strong></div>
                <div className="metric-row"><span>Coordinates:</span> <strong>{storm.lat}°N, {storm.lon}°E</strong></div>
                <div className="metric-row"><span>Historical Peak:</span> <strong>{storm.class}</strong></div>
                <button className="submit-btn" style={{ marginTop: '1rem' }} onClick={() => loadPreset(storm)}>
                  Load Into Predictor
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* TAB 3: MODEL DIAGNOSTICS */}
      {activeTab === 'diagnostics' && (
        <div className="card">
          <h2>Deep Learning Architecture & Specifications</h2>
          <div className="diagnostics-grid">
            <div className="diag-item">
              <Cpu size={24} color="var(--accent-cyan)" />
              <div>
                <strong>Backbone Architecture</strong>
                <p>ResNet-18 Transfer Learning Model (Deep Residual Convolutional Network)</p>
              </div>
            </div>

            <div className="diag-item">
              <FileText size={24} color="var(--accent-cyan)" />
              <div>
                <strong>Input Modalities</strong>
                <p>Multi-modal Fusion: Normalized Infrared Satellite Imagery (224x224x3) + Tabular Meteorological Metrics (MinMax Scaled)</p>
              </div>
            </div>

            <div className="diag-item">
              <Activity size={24} color="var(--accent-cyan)" />
              <div>
                <strong>Classification Classes</strong>
                <p>5 Dvorak Categories: Depression, Deep Depression, Cyclonic Storm, Severe CS, Very Severe CS</p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;