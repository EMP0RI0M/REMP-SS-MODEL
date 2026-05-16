import requests
import json

import os
API_KEY = os.environ.get("OPENROUTER_API_KEY", "your-api-key-here")
MODEL = "baidu/cobuddy:free"

def test_api():
    print(f"Testing key: {API_KEY[:10]}...")
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            },
            data=json.dumps({
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": "Hello, this is a test."}
                ]
            })
        )
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.text}")
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    test_api()
