from flask import Flask, jsonify, request
import requests
import pandas as pd
from datetime import datetime

app = Flask(__name__)

def fetch_random_user_data(num_users=5):
    """Fetch random user data from API"""
    print(f"Fetching {num_users} users from API...")
    url = f"https://randomuser.me/api/?results={num_users}"
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        return data['results']
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
        return None

def process_user_data(users):
    """Process user data using pandas"""
    if not users:
        return None
    
    user_list = []
    for user in users:
        user_info = {
            'name': f"{user['name']['first']} {user['name']['last']}",
            'email': user['email'],
            'country': user['location']['country'],
            'age': user['dob']['age'],
            'gender': user['gender']
        }
        user_list.append(user_info)
    
    df = pd.DataFrame(user_list)
    
    # Calculate statistics
    stats = {
        'average_age': float(df['age'].mean()),
        'country_distribution': df['country'].value_counts().to_dict(),
        'gender_distribution': df['gender'].value_counts().to_dict(),
        'total_users': len(df)
    }
    
    return {
        'users': user_list,
        'statistics': stats
    }

# API Endpoints
@app.route('/', methods=['GET'])
def home():
    """Home endpoint"""
    return jsonify({
        'message': 'Welcome to Random User Analyzer API',
        'endpoints': {
            '/': 'Home - API information',
            '/health': 'Health check',
            '/api/users': 'Get random user data (GET)',
            '/api/users?count=N': 'Get N random users'
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

@app.route('/api/users', methods=['GET'])
def get_users():
    """Get random user data"""
    # Get count from query parameter (default 10)
    count = request.args.get('count', default=10, type=int)
    
    # Validate count
    if count < 1 or count > 100:
        return jsonify({'error': 'Count must be between 1 and 100'}), 400
    
    # Fetch and process data
    users = fetch_random_user_data(num_users=count)
    
    if users is None:
        return jsonify({'error': 'Failed to fetch user data'}), 500
    
    result = process_user_data(users)
    
    if result is None:
        return jsonify({'error': 'Failed to process user data'}), 500
    
    return jsonify(result)

if __name__ == '__main__':
    # Run on 0.0.0.0 to allow external access from Docker
    app.run(host='0.0.0.0', port=5000, debug=True)
