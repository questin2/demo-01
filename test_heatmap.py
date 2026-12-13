import requests
import json
import time

url = "http://localhost:8000/api/diagnosis/predict"
file_path = r"d:\毕业论文\数据集\archive\images\images_normalized\1000_IM-0003-2001.dcm.png"

print("开始测试，带热力图生成（可能需要较长时间）...")
start = time.time()

with open(file_path, "rb") as f:
    files = {"file": f}
    data = {"use_ai": "false", "generate_heatmap": "true"}
    response = requests.post(url, files=files, data=data, timeout=300)

elapsed = time.time() - start
print(f"请求耗时: {elapsed:.1f}s")
print("Status code:", response.status_code)

result = response.json()
print("\nResults with heatmaps:")
for r in result.get("results", []):
    has_heatmap = "yes" if r.get("heatmap") else "no"
    heatmap_size = len(r["heatmap"]) if r.get("heatmap") else 0
    print(f"  {r['label']}: {r['probability']*100:.1f}% - heatmap: {has_heatmap} ({heatmap_size} chars)")

print("\nImage quality score:", result.get("image_quality", {}).get("score"))
