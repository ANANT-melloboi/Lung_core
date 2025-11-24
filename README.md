# LungCore - Pneumonia Detection App

This application uses machine learning techniques to assist in medical diagnosis by detecting pneumonia from chest X-ray images. The tool demonstrates how image analysis can be applied to radiographic images for automated disease detection.

## Features

- Upload chest X-ray images in JPG, JPEG, or PNG format
- Automated pneumonia detection using enhanced image analysis techniques
- Visual results with confidence scores
- Detailed documentation about how the model works
- Responsive web interface built with Streamlit

## How It Works

The application analyzes chest X-ray images using a multi-feature approach:

1. **Intensity Analysis**: Measures variation in pixel intensities
2. **Texture Analysis**: Evaluates texture patterns using Local Binary Pattern approximation
3. **Edge Detection**: Identifies structural complexity using Canny edge detection
4. **Combined Scoring**: Weighs all features to produce a pneumonia probability score

## Requirements

- Python 3.7+
- All dependencies listed in [requirements.txt](file:///d:/My%20Projects/project%201/streamlit/pneumonia_detection/requirements.txt)

## Installation

1. Clone or download this repository
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```bash
   streamlit run app.py
   ```
2. Open your web browser to the URL provided (typically http://localhost:8501)
3. Upload a chest X-ray image using the file uploader
4. View the analysis results and confidence scores

## Model Information

This application currently uses a simulation model for demonstration purposes. The model analyzes multiple image features to estimate the probability of pneumonia:

- **Intensity variation** (standard deviation)
- **Mean intensity**
- **Texture patterns** (Local Binary Pattern approximation)
- **Edge density** (Canny edge detection)

The model combines these features with weighted importance to provide more accurate results than simple heuristics.

## Important Disclaimer

**This is a demonstration tool only.** It is not intended for actual medical diagnosis. Always consult with qualified healthcare professionals for proper medical diagnosis and treatment.

## Future Improvements

For a production system, the following enhancements could be implemented:

1. Integration with a real trained deep learning model
2. Multi-class classification for specific conditions
3. Validation with medical professionals
4. Integration with more diverse datasets

## References

1. Kermany, D. S., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning.
2. Rajpurkar, P., et al. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays.
3. Wang, X., et al. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases.