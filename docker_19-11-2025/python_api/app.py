from flask import Flask
import requests
import pandas as pd
from datetime import datetime

app = Flask(__name__)

def fetch_random_user_data(num_users=10):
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
        return "<h2>No data to process</h2>"
    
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
    
    # Build HTML output similar to original script
    html_output = "<h1>Random User Data Analyzer</h1>"
    html_output += "<hr>"
    
    # Display data table
    html_output += "<h2>User Data</h2>"
    html_output += df.to_html(index=False, border=1)
    
    # Display analysis
    html_output += "<h2>Analysis</h2>"
    html_output += f"<p><strong>Average age:</strong> {df['age'].mean():.1f} years</p>"
    
    html_output += "<p><strong>Country distribution:</strong></p>"
    html_output += "<ul>"
    for country, count in df['country'].value_counts().items():
        html_output += f"<li>{country}: {count}</li>"
    html_output += "</ul>"
    
    html_output += "<p><strong>Gender distribution:</strong></p>"
    html_output += "<ul>"
    for gender, count in df['gender'].value_counts().items():
        html_output += f"<li>{gender}: {count}</li>"
    html_output += "</ul>"
    
    html_output += "<hr>"
    html_output += "<p><em>Analysis complete!</em></p>"
    
    return html_output

@app.route('/')
def home():
    """Main page - fetches and displays user data"""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Random User Analyzer</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 40px;
                background-color: #f5f5f5;
            }
            h1 {
                color: #333;
            }
            table {
                border-collapse: collapse;
                width: 100%;
                margin: 20px 0;
                background-color: white;
            }
            th, td {
                padding: 12px;
                text-align: left;
                border: 1px solid #ddd;
            }
            th {
                background-color: #4CAF50;
                color: white;
            }
            tr:nth-child(even) {
                background-color: #f2f2f2;
            }
        </style>
    </head>
    <body>
    """
    
    # Fetch and process data
    users = fetch_random_user_data(num_users=10)
    
    if users:
        html += process_user_data(users)
    else:
        html += "<h2>Failed to fetch user data</h2>"
    
    html += """
    </body>
    </html>
    """
    
    return html

if __name__ == '__main__':
    # Run on 0.0.0.0 to allow external access from Docker
    app.run(host='0.0.0.0', port=5000, debug=True)
