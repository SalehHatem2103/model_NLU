import requests
import time

print("Waiting for server to be ready...")
time.sleep(5)

for attempt in range(3):
    try:
        print(f"Attempt {attempt+1}...")
        r = requests.get('http://127.0.0.1:5000', timeout=30)
        print(f"Status: {r.status_code}")
        print(f"Content length: {len(r.text)}")
        if 'SANAD' in r.text:
            print("✅ SANAD found in page")
        if 'Response Templates' in r.text:
            print("✅ Response Templates tab found")
        if 'template-intent' in r.text:
            print("✅ Template intent dropdown found")
        break
    except Exception as e:
        print(f"Error: {e}")
        time.sleep(3)