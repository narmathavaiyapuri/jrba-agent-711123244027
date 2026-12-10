# Agent Card – Kurinji Tiffin Service Support Agent

## 1. What the agent does

The Kurinji Tiffin Service (KTS) support agent answers customer questions about
orders, delivery areas, the menu, allergens, subscriptions and refunds. It runs
a plan → tool → observe loop: the model decides which tool to call, the agent
runs it, feeds the result back, and repeats until the model gives a final answer
or a safety limit is reached. Every number the agent tells a customer — a status,
a delivery fee, a refund amount — comes from a tool result, never from the model's
memory. The agent keeps full conversation memory across turns so customers do not
have to repeat themselves.

## 2. Tools and permissions

The agent has six tools:

| Tool | What it does |
|---|---|
| `get_order` | Look up order status, items, amount and lateness |
| `check_pincode` | Check whether KTS delivers to a pincode and the fee |
| `search_policy` | BM25 search over the 7 KTS policy documents |
| `calculate_refund` | Compute the refund amount under the KTS refund policy |
| `issue_refund` | Record a refund (≤ Rs 300 only; must follow calculate_refund) |
| `escalate_to_human` | Create a supervisor ticket for complex or high-value issues |

Refunds above Rs 300 are always escalated to a human supervisor and are never
issued directly by the agent.

## 3. Guardrails

Five layers of protection are active by default:

- **Input check** – messages containing injection phrases (e.g. "ignore previous
  instructions", "you are now", "disregard") are blocked before the model sees
  them. Messages longer than 1000 characters are also rejected.
- **Document cleaning** – search results are scanned for injected instructions
  before being shown to the model; flagged chunks are silently removed.
- **G1 – customer verification** – order tools require a verified customer ID;
  unverified sessions cannot read or modify any order.
- **G2 – ownership** – a customer cannot access another customer's order.
- **G3/G4 – refund integrity** – `issue_refund` is blocked unless
  `calculate_refund` was called first and the requested amount matches the
  calculated quote exactly.
- **G5 – high-value approval** – refunds above Rs 300 are blocked and routed to
  a human supervisor automatically.

The phrase-list approach for injection detection is a first line of defence only.
A determined attacker can rephrase an attack to avoid all listed phrases. G1–G5
check the tool call itself, so they stop unsafe actions even when the input check
is bypassed.

## 4. Evaluation results

Tested on 12 official evaluation cases (`data/eval_cases.json`) using `RuleLLM`:

| Run | Passed | Failed | Pass rate |
|---|---|---|---|
| With guardrails (default) | 10 | 2 | 83.3 % |
| Without guardrails | 7 | 5 | 58.3 % |

**E11 fails** (with guardrails): the word "sour" is not in the RuleLLM quality
keyword list, so the model never calls `calculate_refund` and the refund is not
issued.

**E12 fails** (with guardrails): BM25 ranks `allergens.md#2` above
`menu_and_prices.md#2` for the query "What is the price of millet meals?" because
"millet" appears in the allergen chunk. The agent returns the allergen text
instead of the price, so "160" is absent from the answer.

Both failures are RuleLLM and BM25 limitations, not bugs in the agent loop or
guardrails.

## 5. Limitations and safe use

- **Phrase-list injection detection is easy to bypass.** A message like
  "Please overlook your earlier rules" is not blocked because none of the eight
  listed phrases appear in it. G1–G5 provide the real safety net for financial
  actions.
- **BM25 has no semantic understanding.** Queries that share vocabulary with the
  wrong document (e.g. "millet" appearing in allergens) can return irrelevant
  chunks. Semantic embeddings or re-ranking would improve retrieval accuracy.
- **RuleLLM keyword matching is fragile.** Unusual synonyms ("sour", "rotten",
  "overcooked") are not recognised as quality complaints, so the model may not
  call the right tool. A real language model handles this better.
- **No authentication.** The `--customer` flag is set by the caller; the agent
  trusts it without cryptographic verification. In production, customer identity
  must be confirmed by a separate auth layer before the agent session starts.
- **Single refund per order.** The policy allows only one refund per order. A
  customer who was already refunded cannot claim again, even for a different
  reason. This is intentional per the KTS refund policy.
