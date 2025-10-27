# 🎨 AI Art Detection System

A sophisticated web-based application that uses deep learning to detect whether images are AI-generated or created by humans. Built with Flask and TensorFlow, featuring an intuitive interface and comprehensive analysis tools.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-orange.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

### 🔍 **Single Image Analysis**
- Upload and analyze individual images
- Real-time confidence scoring
- Grad-CAM heatmap visualization
- EXIF metadata analysis for definitive detection
- Image quality assessment

### 📁 **Batch Processing**
- Analyze up to 5 images simultaneously
- Filter and sort results (AI/NOT AI, confidence levels)
- Export results to CSV
- Batch statistics dashboard

### 📊 **Advanced Analytics**
- **Heatmap Visualization**: See which parts of the image triggered AI detection
- **Metadata Detection**: Automatic camera EXIF data analysis
- **Quality Assessment**: Resolution, compression, and format analysis
- **Confidence Breakdown**: Detailed prediction explanations

### 📄 **Export & Reporting**
- Generate professional PDF reports
- CSV export for batch results
- Analysis history with search and filtering
- Dark mode support

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- 4GB+ RAM recommended

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/ErickLorus/AI-ART_DETECTION.git
   cd AI-ART_DETECTION
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure model file is present**
   - The `THEBESTONE.keras` model file should be in the root directory
   - Note: Model file is ~107MB

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Open in browser**
   ```
   http://127.0.0.1:5000
   ```

## 📁 Project Structure

```
AI-ART_DETECTION/
├── app.py                      # Main Flask application
├── THEBESTONE.keras            # Trained EfficientNet-B3 model
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── README_heatmap.md          # Heatmap documentation
├── .gitignore                 # Git ignore rules
├── static/
│   ├── uploads/               # Uploaded images
│   ├── heatmaps/              # Generated heatmaps
│   └── pdfs/                  # Exported PDF reports
└── templates/
    ├── index_minimal.html     # Homepage
    ├── analyze_minimal.html   # Single image analysis
    └── batch_minimal.html     # Batch processing
```

## 🎯 How It Works

### Detection Methods

1. **Neural Network Analysis (EfficientNet-B3)**
   - Trained on AI-generated vs human-made artwork
   - Provides confidence scores (0-100%)
   - Generates Grad-CAM heatmaps showing decision factors

2. **Metadata Analysis**
   - Checks EXIF data for camera information
   - Identifies AI generation software signatures
   - Provides definitive detection when camera metadata is present

### Supported Formats
- PNG
- JPEG/JPG

## 📊 Usage Examples

### Single Image Analysis
1. Navigate to the "Analyze" page
2. Upload an image (PNG/JPEG)
3. View results including:
   - Prediction (AI-generated or NOT AI)
   - Confidence percentage
   - Heatmap visualization
   - Image metadata
   - Quality assessment

### Batch Processing
1. Navigate to the "Batch Analysis" page
2. Upload multiple images (max 5)
3. View summary statistics
4. Filter/sort results
5. Export to CSV or PDF

## 🔧 Configuration

### File Size Limits
- Single upload: 10MB
- Batch upload: 50MB total
- Max batch size: 5 images

### Modifying Limits
Edit `app.py`:
```python
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
MAX_BATCH_SIZE = 5
```

## 🌙 Features Highlight

- **Dark Mode**: Automatic theme switching
- **Responsive Design**: Works on desktop and mobile
- **Analysis History**: Saves recent analyses locally
- **Quality Indicators**: Warns about low-quality images
- **Interactive UI**: Click-to-zoom images, expandable sections

## ⚠️ Important Notes

- **Best for**: Digital artwork and illustrations
- **Limited accuracy on**: Photographs, portraits, heavily edited images
- **Model size**: ~107MB (not included in some deployments)
- **Local storage**: History saved in browser localStorage

## 🛠️ Technologies Used

- **Backend**: Flask (Python)
- **ML Framework**: TensorFlow 2.19
- **Model**: EfficientNet-B3
- **Image Processing**: OpenCV, PIL
- **PDF Generation**: ReportLab
- **Frontend**: Vanilla JavaScript, CSS3, HTML5

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👤 Author

**Erick Lorus**
- GitHub: [@ErickLorus](https://github.com/ErickLorus)

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📞 Support

If you encounter any issues or have questions:
1. Check existing [Issues](https://github.com/ErickLorus/AI-ART_DETECTION/issues)
2. Create a new issue with details

## 🙏 Acknowledgments

- EfficientNet architecture by Google Research
- Grad-CAM visualization technique
- Flask and TensorFlow communities

---

**⚡ Note**: This is a research/educational project. Results should be interpreted as indicators rather than absolute truth. Always verify with multiple methods when accuracy is critical.
