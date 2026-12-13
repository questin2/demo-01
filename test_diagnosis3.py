import requests
import json

url = "http://localhost:8000/api/diagnosis/predict"
file_path = r"d:\毕业论文\数据集\archive\images\images_normalized\1000_IM-0003-2001.dcm.png"

with open(file_path, "rb") as f:
    files = {"file": f}
    data = {"use_ai": "true", "generate_heatmap": "false"}
    response = requests.post(url, files=files, data=data, timeout=120)

result = response.json()
print("Status code:", response.status_code)
print("\nImage quality:", json.dumps(result.get("image_quality"), ensure_ascii=False, indent=2))
print("\n\nSummary:")
print(result.get("summary", "N/A"))
