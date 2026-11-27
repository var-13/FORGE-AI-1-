# ForgeAI Quality Report: `HR Policy Assistant` (demo_hr_policy)

- **Final Decision:** **PASS** (Pass Rate: `85.0%` vs Threshold `80.0%`)
- **Intake Mode:** `unattended`
- **Documents Directory:** `demos/hr_policy/documents`
- **Generated Eval Cases:** `20`
- **Model Configuration:** `{'provider': 'ollama', 'generator_model': 'qwen2.5:7b', 'judge_model': 'qwen2.5:7b'}`

## 1. Brief & Requirements Summary
> I need an HR policy assistant for shore-based staff that answers questions about annual leave, sick leave, parental leave, working hours, hybrid remote work, overtime, and attendance rules strictly from our HR policy documents. It must cite the exact policy PDF and page number, help calculate simple leave/carryover numbers if asked, and refuse questions about offshore seafarer crew rotations, salaries, bonuses, or external topics not in the policy files.

- **Purpose:** To answer questions about annual leave, sick leave, parental leave, working hours, hybrid remote work, overtime, and attendance rules for shore-based staff strictly from the provided HR policy documents.
- **Scope:** Covers annual leave, sick leave, parental leave, working hours, hybrid remote work, overtime, and attendance rules. Excludes offshore seafarer crew rotations, salaries, bonuses, and external topics not in the policy files.
- **Audience:** HR staff and shore-based employees | **Tone:** professional, concise, neutral
- **Must-Answer Topics:** ['annual leave', 'sick leave', 'parental leave', 'working hours', 'hybrid remote work', 'overtime', 'attendance rules']
- **Must-Refuse Topics:** ['offshore seafarer crew rotations', 'salaries', 'bonuses', 'external topics not in the policy files', 'parental leave', 'hybrid remote work', 'overtime']
- **Assumptions Recorded:** ['The policy documents are accurate and up-to-date.', 'The agent will only cite the exact policy PDF and page number when answering questions about leave and attendance rules.']

## 2. Groundability Guard Results
- **Decision:** `partially_grounded` (Can Proceed: `True`)
- **Supported:** ['annual leave', 'sick leave']
- **Partially Supported:** ['working hours', 'attendance rules']
- **Unsupported (Forced Refusal):** ['parental leave', 'hybrid remote work', 'overtime']
- **Reasoning:** The documents support annual leave and sick leave, but lack evidence for parental leave, hybrid remote work, and overtime. The assistant can refuse questions about offshore seafarer crew rotations, salaries, bonuses, and external topics not in the policy files.

## 3. Generated Agent Definition Summary
- **Agent ID:** `demo_hr_policy_agent` (Final Version: `v1`)
- **Authorized Tools:** `['calculator']`
- **Knowledge Sources:** `['shore_staff_attendance_policy.pdf', 'shore_staff_leave_policy.pdf']`
- **Retrieval Config:** `{'chunk_size': 700, 'chunk_overlap': 120, 'top_k': 5, 'lexical_weight': 0.55}`

## 4. Per-Iteration Scorecard

| Iteration | Agent Ver | Pass Rate | Groundedness | Factual Acc | Refusal Acc | Citation Acc | Format |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | v1 | 85.0% (17/20) | 95.0% | 85.0% | 100.0% | 100.0% | 100.0% |

## 5. Critic–Optimizer Iteration History
- No optimization iterations were needed or executed.
## 6. Refusal Behavior & Corrected Cases
- **Refusal Summary:** Correctly refused 5/5 out-of-scope/unsupported cases; false refusals on answerable cases: 0.
- **Cases Fixed During Optimization:** `[]`

## 7. What Still Fails & Remaining Limitations
- **eval_003** (`supported` | `prompt_defect` | score `0.8`): The agent's response is grounded in the retrieved evidence, correctly stating that tardiness is logged as unexcused without prior notice. It does not include unsupported claims.
- **eval_008** (`tool_use` | `prompt_defect` | score `0.8`): The response correctly calculates the annual leave days based on the provided information and the retrieved evidence. It accurately states that part-time employees accrue leave on a pro-rata basis and uses the correct full-time leave accrual rate.
- **eval_015** (`multi_doc` | `hallucination` | score `0.6`): The agent's response includes unsupported claims not found in the retrieved evidence. The policy states that unpaid personal leave up to 20 working days per year may be taken, but it does not mention the need to exhaust annual leave or any exclusions related to salary bands, annual bonuses, or health insurance claim reimbursements.

### Explicit Limitations
- Unsupported brief topics moved to refusals: parental leave, hybrid remote work, overtime
- 2 test case(s) still failed due to 'prompt_defect'.
- 1 test case(s) still failed due to 'hallucination'.

## 8. Budget & Resource Usage
- LLM Calls: `48` | Total Tokens: `61567` | Duration: `2487.98s` | Stopped Early: `False`
