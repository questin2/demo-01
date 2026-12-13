import requests
import json

url = "http://localhost:8000/api/diagnosis/predict"
file_path = r"d:\毕业论文\数据集\archive\images\images_normalized\1000_IM-0003-2001.dcm.png"

with open(file_path, "rb") as f:
    files = {"file": f}
    data = {"use_ai": "false", "generate_heatmap": "false"}
    response = requests.post(url, files=files, data=data)

print("Status code:", response.status_code)
print("\nFull response keys:", list(response.json().keys()))
print("\nFull response:", json.dumps(response.json(), ensure_ascii=False, indent=2)[:2000])
