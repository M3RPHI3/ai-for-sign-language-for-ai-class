from flask import Flask, render_template, request, jsonify
from inference import SignRecognizer

app = Flask(__name__)
recognizer = SignRecognizer()

@app.get('/')
def index():
    return render_template('index.html')

@app.post('/api/predict')
def predict():
    data = request.get_json(silent=True) or {}
    image = data.get('image')
    if not image:
        return jsonify({'error': 'missing image'}), 400
    return jsonify(recognizer.predict_data_url(image))

@app.get('/api/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': recognizer.model_loaded})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
