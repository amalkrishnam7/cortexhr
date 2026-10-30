
import csv
import json
from pathlib import Path
from collections import defaultdict

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DIALOGUE_FILE = (
    PROJECT_ROOT / "03_Data" / "csv" / "chatbot_dialogues.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "day10"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "http://127.0.0.1:8000/v1/chat"

# Use verified demo accounts for each role.
DEMO_USERS = {
    "employee": "EMP-0002",
    "hr": "EMP-0011",
}

dialogues = defaultdict(list)

with open(DIALOGUE_FILE, encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        dialogues[row["dialogue_id"]].append(row)

results = []
transcripts = {}

with httpx.Client(timeout=15.0) as client:

    for dialogue_id, turns in sorted(dialogues.items()):

        session_id = f"task10-{dialogue_id}"
        transcript = []

        for turn in turns:
            role = turn["user_role"].strip().lower()
            employee_id = DEMO_USERS[role]

            message = turn["text"]
            expected_intent = turn["expected_intent"]

            response = client.post(
                API_URL,
                headers={"X-Demo-User": employee_id},
                json={
                    "message": message,
                    "session_id": session_id,
                    "user_role": role.upper(),
                },
            )

            response.raise_for_status()
            data = response.json()

            actual_intent = data["intent"]

            passed = actual_intent == expected_intent

            record = {
                "dialogue_id": dialogue_id,
                "turn_no": turn["turn_no"],
                "role": role,
                "message": message,
                "expected_intent": expected_intent,
                "actual_intent": actual_intent,
                "passed": passed,
                "reply": data["reply"],
                "slots": data.get("slots", {}),
            }

            results.append(record)
            transcript.append(record)

            print(
                f"{dialogue_id} Turn {turn['turn_no']}: "
                f"{'PASS' if passed else 'CHECK'} "
                f"| Expected: {expected_intent} "
                f"| Actual: {actual_intent}"
            )

        transcripts[dialogue_id] = transcript

# Save all turn results.
csv_path = OUTPUT_DIR / "dialogue_test_results.csv"

with open(csv_path, "w", encoding="utf-8", newline="") as file:
    fields = [
        "dialogue_id",
        "turn_no",
        "role",
        "message",
        "expected_intent",
        "actual_intent",
        "passed",
        "reply",
        "slots",
    ]

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()

    for record in results:
        row = record.copy()
        row["slots"] = json.dumps(row["slots"], ensure_ascii=False)
        writer.writerow(row)

# Save full transcripts.
json_path = OUTPUT_DIR / "all_dialogue_transcripts.json"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(transcripts, file, indent=2, ensure_ascii=False)

# Save two multi-turn transcripts as separate evidence files.
for dialogue_id in ["DLG-01", "DLG-07"]:
    if dialogue_id in transcripts:
        path = OUTPUT_DIR / f"{dialogue_id.lower()}_transcript.json"

        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                transcripts[dialogue_id],
                file,
                indent=2,
                ensure_ascii=False,
            )

passed_count = sum(record["passed"] for record in results)
total_count = len(results)

summary = (
    f"Dialogues tested: {len(dialogues)}\n"
    f"Turns tested: {total_count}\n"
    f"Intent matches: {passed_count}\n"
    f"Intent mismatches: {total_count - passed_count}\n"
)

(OUTPUT_DIR / "dialogue_test_summary.txt").write_text(
    summary,
    encoding="utf-8",
)

print("\n" + summary)
print(f"Results saved in: {OUTPUT_DIR}")
