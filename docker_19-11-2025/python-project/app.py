import requests
import pandas as pd
from datetime import datetime
import json

def fetch_random_user_data(num_users=5):
    """
    Fetch random user data from a free API
    """
    print("Fetching user data from API...")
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
    """
    Process and analyze user data using pandas
    """
    if not users:
        print("No data to process")
        return
    
    # Extract relevant information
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
    
    # Create DataFrame
    df = pd.DataFrame(user_list)
    
    # Display data
    print("\n=== User Data ===")
    print(df.to_string(index=False))
    
    # Perform analysis
    print("\n=== Analysis ===")
    print(f"Average age: {df['age'].mean():.1f} years")
    print(f"\nCountry distribution:")
    print(df['country'].value_counts())
    print(f"\nGender distribution:")
    print(df['gender'].value_counts())

def main():
    """
    Main function
    """
    print("=" * 50)
    print("Random User Data Analyzer")
    print("=" * 50)
    
    users = fetch_random_user_data(num_users=10)
    process_user_data(users)
    
    print("\n" + "=" * 50)
    print("Analysis complete!")
    print("=" * 50)

if __name__ == "__main__":
    main()
