from flask import Flask, request, jsonify
from flask_cors import CORS
from fraud_detector import assess_ethereum_address
import os

app = Flask(__name__)
CORS(app)  # allow frontend (Next.js) to call backend

@app.route('/api/check_address', methods=['POST'])
def check_address():
    try:
        data = request.get_json()
        address = data.get('address', '')

        # Validate address format
        if not address.startswith('0x') or len(address) != 42:
            return jsonify({
                'error': 'Invalid Ethereum address format'
            }), 400

        fraud_probability = assess_ethereum_address(address)
        fraud_percentage = fraud_probability * 100

        if fraud_probability > 0.7:
            risk_level = "High Risk"
            color = "#ff4444"
        elif fraud_probability >= 0.4:
            risk_level = "Medium Risk"
            color = "#ffaa44"
        else:
            risk_level = "Low/No Risk"
            color = "#44cc44"

        return jsonify({
            'address': address,
            'fraud_probability': round(fraud_percentage, 2),
            'risk_level': risk_level,
            'color': color
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5001, debug=True)