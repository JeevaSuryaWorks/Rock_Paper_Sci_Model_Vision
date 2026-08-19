# AI Rock Paper Scissors

A Flask web application that uses a Keras image-classification model to recognize Rock, Paper, or Scissors from a webcam image and play a round against the computer.

The trained model is stored with [Git LFS](https://git-lfs.com/) because it is a binary Keras model file.

## Features

- Live webcam preview in the browser
- Captures a webcam frame and sends it to Flask
- Resizes and normalizes the image for the Keras model
- Displays the predicted gesture and confidence score
- Generates a random computer move
- Calculates the winner using standard Rock-Paper-Scissors rules
- Includes a health-check endpoint for the model status

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── Model RPS/
│   ├── keras_model.h5
│   └── labels.txt
├── templates/
│   └── index.html
├── .gitattributes
└── .gitignore
```

`Model RPS/keras_model.h5` is managed by Git LFS. The local `venv/` directory and generated Python files are excluded from Git.

## Requirements

- Windows, macOS, or Linux
- Python 3.9 or newer recommended
- Git
- Git LFS
- A modern browser with webcam support
- Permission to access the webcam

TensorFlow installation can vary by operating system and Python version. Use a Python version supported by the TensorFlow release installed in your environment.

## Clone the Repository

Because the model is stored in Git LFS, install and initialize Git LFS before cloning:

```powershell
git lfs install
git clone https://github.com/JeevaSuryaWorks/Rock_Paper_Sci_Model_Vision.git
cd Rock_Paper_Sci_Model_Vision
```

If the repository was cloned before Git LFS was initialized, download the model with:

```powershell
git lfs pull
```

Verify that the model is present and tracked by LFS:

```powershell
git lfs ls-files
```

The output should include:

```text
Model RPS/keras_model.h5
```

## Installation

Create and activate a virtual environment from the project directory:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the Python dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source venv/bin/activate
```

## Model Paths

The current `app.py` points to the model and labels using absolute Windows paths:

```python
MODEL_PATH = r"\keras_model.h5"
LABELS_PATH = r"\labels.txt"
```

When running the project on another computer, update these two values to match the local project directory before starting the app. The files must be:

- `Model RPS/keras_model.h5`
- `Model RPS/labels.txt`

The labels file should contain one class per line. The supported gesture names should include `Rock`, `Paper`, and `Scissors`, for example:

```text
0 Rock
1 Paper
2 Scissors
```

## Run the Application

Start the Flask server:

```powershell
python app.py
```

Open the application at:

```text
http://127.0.0.1:5000
```

Allow camera access when the browser requests it. Show one gesture to the camera and click **Capture & Play**. Click **Reset** to clear the previous round.

The development server runs on `127.0.0.1:5000` with Flask debug mode enabled.

## API Endpoints

### `GET /`

Returns the web application interface.

### `POST /predict`

Accepts a captured image as multipart form data using the field name `image`.

Example request:

```bash
curl -X POST -F "image=@webcam.jpg" http://127.0.0.1:5000/predict
```

Successful response:

```json
{
  "success": true,
  "gesture": "rock",
  "original_label": "Rock",
  "confidence": 98.42,
  "computer": "scissors",
  "winner": "player",
  "result": "You Win!"
}
```

Possible `winner` values are `player`, `computer`, and `draw`.

### `GET /health`

Returns the model loading state and available classes:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "classes": ["Rock", "Paper", "Scissors"]
}
```

## Image Preprocessing

The backend prepares each uploaded image as follows:

1. Converts it to RGB.
2. Resizes it to `224 x 224` pixels.
3. Converts it to a `float32` NumPy array.
4. Adds a batch dimension.
5. Normalizes pixel values from `[0, 255]` to `[-1, 1]`.

These steps match the common export format used by Teachable Machine image models.

## Git LFS Workflow

Track the model file before committing model changes:

```powershell
git lfs track "Model RPS/*.h5"
git add .gitattributes "Model RPS/keras_model.h5"
git commit -m "Update classification model"
git push origin main
```

Confirm the model is an LFS file rather than a normal Git blob:

```powershell
git lfs ls-files
```

Do not commit the local `venv/` directory.

## Troubleshooting

### Model file not found

Confirm that Git LFS downloaded the model:

```powershell
git lfs pull
Get-Item "Model RPS\keras_model.h5"
```

Also check that `MODEL_PATH` and `LABELS_PATH` in `app.py` point to the current machine’s project directory.

### Camera access fails

- Allow camera permission for `127.0.0.1` in the browser.
- Confirm that another application is not using the webcam.
- Use a modern browser and reload the page after granting permission.

### Prediction returns an unknown gesture

The labels file must contain recognizable gesture names. Use `Scissors` rather than an abbreviated label such as `Sci`, or update `normalize_gesture()` in `app.py` to support the label used by the trained model.

### TensorFlow installation fails

Confirm the Python version is supported by the installed TensorFlow release. Creating a fresh virtual environment and upgrading `pip` often resolves dependency-installation issues.

## Development Notes

This project uses Flask’s development server and is intended for local development or demonstration. For production deployment, disable debug mode and run Flask behind a production WSGI server such as Waitress or Gunicorn, depending on the target operating system.

## License

No license has been specified for this project yet. Add a license file before distributing the application publicly.
