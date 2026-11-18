
import json
import time
import statistics
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

# Live Railway API
API_URL = "https://cortexhr-production-fe1f8528.up.railway.app/v1/anomaly/attendance"

TOTAL_REQUESTS = 100
MAX_WORKERS = 100

# Sample attendance data
payload = {
    "employee_id": "LOAD-TEST-001",
    "scheduled_days": 22,
    "present_days": 21,
    "avg_hours_worked": 8,
    "attendance_rate": 0.95,
    "late_arrivals": 1,
    "unpaid_absence_days": 0,
    "overtime_hours": 5
}

def send_request(request_number):
    data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-Demo-User": "EMP-0011"
        },
        method="POST"
    )

    start = time.perf_counter()

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            response.read()
            elapsed = time.perf_counter() - start

            return {
                "request": request_number,
                "status": response.status,
                "time": elapsed,
                "success": 200 <= response.status < 300
            }

    except urllib.error.HTTPError as error:
        return {
            "request": request_number,
            "status": error.code,
            "time": time.perf_counter() - start,
            "success": False
        }

    except Exception as error:
        return {
            "request": request_number,
            "status": str(error),
            "time": time.perf_counter() - start,
            "success": False
        }


print("CortexHR Load Test")
print("=" * 50)
print(f"Total requests: {TOTAL_REQUESTS}")
print(f"Concurrent workers: {MAX_WORKERS}")
print("Starting test...\n")

overall_start = time.perf_counter()
results = []

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = [
        executor.submit(send_request, i + 1)
        for i in range(TOTAL_REQUESTS)
    ]

    for future in as_completed(futures):
        result = future.result()
        results.append(result)

total_time = time.perf_counter() - overall_start

successful = [r for r in results if r["success"]]
failed = [r for r in results if not r["success"]]
response_times = [r["time"] for r in results]

print("\nLOAD TEST RESULTS")
print("=" * 50)
print(f"Total requests:       {TOTAL_REQUESTS}")
print(f"Successful requests:  {len(successful)}")
print(f"Failed requests:      {len(failed)}")
print(f"Total duration:       {total_time:.2f} seconds")

if response_times:
    print(f"Average response:     {statistics.mean(response_times):.3f} seconds")
    print(f"Median response:      {statistics.median(response_times):.3f} seconds")
    print(f"95th percentile:      {sorted(response_times)[int(0.95 * (len(response_times)-1))]:.3f} seconds")
    print(f"Maximum response:     {max(response_times):.3f} seconds")

if failed:
    print("\nFAILED REQUEST DETAILS:")
    for result in failed[:10]:
        print(result)

print("\n" + "=" * 50)
print("Load test completed.")
