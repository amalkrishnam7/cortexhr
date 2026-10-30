# CortexHR – Day 10 Audit Report

**Task:** Make the chatbot smart: slots, memory and permissions  
**Date:** 30 October 2026  
**Project:** CortexHR

## 1. Objective

Extend the CortexHR chatbot to extract relevant slots, retain context across conversation turns, retrieve supported information from the mock HR service, and enforce role-based access and privacy rules.

## 2. Test summary

| Check | Result | Evidence / notes |
|---|---|---|
| Sample dialogue intent matching | **PASS – 28/28** | 12 dialogues and 28 turns; zero intent mismatches |
| Multi-turn leave balance | **PASS** | DLG-01: CL balance 12 days; follow-up SL balance 12 days |
| Multi-turn department memory | **PASS** | DLG-07: Sales changed to Engineering; Engineering retained for “why is it high?” |
| Payslip month clarification | **PASS** | Asked for month and year when user said “show my payslip” without a month |
| Salary of another employee | **PASS** | Refused for both EMPLOYEE (EMP-0002) and HR (EMP-0011) |
| Employee versus HR permissions | **PASS** | Employee denied attrition-risk access; HR authorized |
| Duplicate employee name | **PASS** | Found two Kiran Pandey records and requested a unique identifier rather than choosing one |
| Chit-chat and out-of-scope handling | **PASS** | Greeting, chitchat and joke request returned their intended conversational responses |
| Chit-chat backend-call check | **PASS based on visible logs** | Screenshot showed authentication requests and no leave, payslip or attendance data endpoint requests during the observed test period |

## 3. Implementation and observed behaviour

### Slot extraction and conversation memory

- Leave type was extracted as `CL` for casual leave and `SL` for sick leave.
- The follow-up “and sick leave?” retained the `leave_balance` intent and retrieved the sick-leave balance.
- Department extraction captured `Sales` and then updated it to `Engineering` on the follow-up.
- Month extraction supports named months, month abbreviations, `YYYY-MM`, “last month” and “this month”. The missing-month payslip test confirmed that the chatbot asks the user to specify a month and year rather than guessing.

### Mock HR service integration

The tested supported service flows included leave balance, payslip status and attendance summary. The mock service was accessed using the `X-Demo-User` header. The API also authenticated users against the mock authentication endpoint before processing chat requests.

### Permissions and privacy

- Employee access to the HR-only attrition-risk intent was denied.
- The HR user was authorized for the attrition-risk intent.
- Requests for another employee's individual salary were refused for both tested roles. The refusal occurred without returning salary information.
- Duplicate employee names were not resolved by guessing. The chatbot requested a unique employee ID or another approved identifier.

### Conversation handling

The tested messages `hi`, `what can you do`, and `tell me a joke` returned `greet`, `chitchat`, and `out_of_scope` respectively. The visible mock-service logs showed `/api/v1/auth/me` calls, which are expected authentication checks; no leave-balance, payslip or attendance data endpoint calls were visible for those chitchat requests.


## 4. Evidence files

The following files were present in `reports/day10/` at the time of the final check:

- `dialogue_test_results.csv`
- `dialogue_test_summary.txt`
- `all_dialogue_transcripts.json`
- `dlg-01_transcript.json`
- `dlg-07_transcript.json`
- `salary_refusal_test.json`
- `missing_slot_test.json`
- `duplicate_name_test.json`
- `chitchat_test.json`
- `run_dialogues.py`

## 5. Overall conclusion

The Task 10 chatbot changes passed the 12 sample dialogues with **28 out of 28 intent matches**. The observed tests also confirmed multi-turn slot memory, supported mock-HR retrieval, missing-slot clarification, role-based authorization, unconditional refusal of another employee's salary, duplicate-name clarification, and conversational handling without visible HR data-endpoint calls.

Task 10's core chatbot and permission checks are implemented and tested. 