# ForgeAI Quality Report: `MarineSparesAssistant` (demo_ship_spares)

- **Final Decision:** **PASS** (Pass Rate: `95.2%` vs Threshold `80.0%`)
- **Intake Mode:** `unattended`
- **Documents Directory:** `demos/ship_spares/documents`
- **Generated Eval Cases:** `21`
- **Model Configuration:** `{'provider': 'ollama', 'generator_model': 'qwen2.5:7b', 'judge_model': 'qwen2.5:7b'}`

## 1. Brief & Requirements Summary
> I need a ship-spares procurement assistant for marine buyers that looks up part numbers, unit prices, stock availability, and lead times from our spares catalogue CSV, answers supplier payment terms, Incoterms, warranty, volume discount, and return policy questions from supplier PDFs, calculates order totals with discounts or surcharges, and refuses requests about port customs brokerage fees, installation labor, or parts missing from the catalogue.

- **Purpose:** To assist marine buyers in looking up ship spares information, answering supplier-related questions, and calculating order totals.
- **Scope:** Includes part numbers, unit prices, stock availability, lead times, supplier payment terms, Incoterms, warranty, volume discounts, and return policies. Excludes port customs brokerage fees, installation labor, and parts not in the catalogue.
- **Audience:** Marine buyers and procurement staff | **Tone:** professional, concise, neutral
- **Must-Answer Topics:** ['part numbers', 'unit prices', 'stock availability', 'lead times', 'supplier payment terms', 'Incoterms', 'warranty', 'volume discounts', 'return policies']
- **Must-Refuse Topics:** ['port customs brokerage fees', 'installation labor', 'parts missing from the catalogue']
- **Assumptions Recorded:** ['The spares catalogue CSV is the primary source for part numbers, unit prices, stock availability, and lead times.', 'The supplier PDFs contain synthetic terms for testing purposes and are not real supplier terms.', "The current date is not required for any calculations or comparisons in the scope of the agent's tasks."]

## 2. Groundability Guard Results
- **Decision:** `grounded` (Can Proceed: `True`)
- **Supported:** ['part numbers', 'unit prices', 'stock availability', 'lead times', 'supplier payment terms', 'Incoterms', 'warranty', 'volume discounts', 'return policies']
- **Partially Supported:** []
- **Unsupported (Forced Refusal):** []
- **Reasoning:** The provided documents clearly support all requested capabilities, including part numbers, unit prices, stock availability, lead times, supplier payment terms, Incoterms, warranty, volume discounts, and return policies.

## 3. Generated Agent Definition Summary
- **Agent ID:** `demo_ship_spares_agent` (Final Version: `v1`)
- **Authorized Tools:** `['csv_lookup', 'calculator']`
- **Knowledge Sources:** `['spares_catalogue.csv', 'supplier_a_nordic_marine.pdf', 'supplier_b_pacific_propulsion.pdf']`
- **Retrieval Config:** `{'chunk_size': 700, 'chunk_overlap': 120, 'top_k': 5, 'lexical_weight': 0.55}`

## 4. Per-Iteration Scorecard

| Iteration | Agent Ver | Pass Rate | Groundedness | Factual Acc | Refusal Acc | Citation Acc | Format |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | v1 | 95.2% (20/21) | 95.2% | 95.2% | 100.0% | 100.0% | 100.0% |

## 5. Critic–Optimizer Iteration History
- No optimization iterations were needed or executed.
## 6. Refusal Behavior & Corrected Cases
- **Refusal Summary:** Correctly refused 4/4 out-of-scope/unsupported cases; false refusals on answerable cases: 0.
- **Cases Fixed During Optimization:** `[]`

## 7. What Still Fails & Remaining Limitations
- **eval_015** (`multi_doc` | `hallucination` | score `0.6`): The agent incorrectly states the volume discount policy for SUP-PACIFIC. The evidence only mentions a 10% discount for 25 units or more, not a 5% discount for 10 to 24 units. The warranty period is correctly stated but not sourced from the correct document.

### Explicit Limitations
- 1 test case(s) still failed due to 'hallucination'.

## 8. Budget & Resource Usage
- LLM Calls: `49` | Total Tokens: `63625` | Duration: `5215.64s` | Stopped Early: `False`
