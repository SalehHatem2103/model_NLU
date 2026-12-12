import requests
import time

url = 'http://127.0.0.1:5000/'

print("Testing page load time...")
start = time.time()
try:
    r = requests.get(url, timeout=30)
    elapsed = time.time() - start
    print(f"Status: {r.status_code}")
    print(f"Length: {len(r.text)} chars")
    print(f"Time: {elapsed:.2f} seconds")

    # Check for key elements
    content = r.text
    if "template-intent" in content:
        print("✅ template-intent found")
    if "showTab" in content:
        print("✅ showTab function found")
    if "generateResponse" in content:
        print("✅ generateResponse function found")
    if "testUtterance" in content:
        print("✅ testUtterance function found")
except Exception as e:
    print(f"Error: {e}")