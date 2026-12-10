# Kurinji Tiffin Service Support Agent – Project Report

## 1. Project Summary
The Kurinji Tiffin Service (KTS) Support Agent is an AI-powered customer support system designed to answer questions about orders, delivery areas, menu items, allergens, subscriptions and refunds. It follows a plan–tool–observe agent loop and maintains conversation history across multiple turns.

## 2. Tools and Retrieval
The system provides six tools: get_order, check_pincode, search_policy, calculate_refund, issue_refund and escalate_to_human. Policy retrieval uses BM25 search across seven KTS policy documents. Refunds above ₹300 require human approval.

## 3. Agent Loop and Memory
The agent interprets requests, selects and executes tools, observes results and continues until it can provide a final response or reaches a safety limit. Conversation history is maintained to support follow-up questions.

## 4. Guardrails and Evaluation
Guardrails include prompt-injection detection, message-length limits, customer verification, order ownership checks, refund quote validation and high-value refund approval. Evaluation on 12 cases achieved 10/12 passes (83.3%) with guardrails enabled and 7/12 (58.3%) without guardrails. E11 exposed a RuleLLM keyword limitation; E12 exposed a BM25 retrieval-ranking limitation.

## 5. Bug Fix Summary
Six bug areas were fixed: nested JSON parsing, system-message preservation during history trimming, missing tool-call handling and maximum-step boundaries, repeated-call argument comparison, token-estimation rounding and phone-number redaction around underscores. Regression tests were added.

## 6. Next Improvements
Future work includes improving retrieval relevance for menu-price questions, expanding refund-quality keyword coverage, adding evaluation cases and testing with additional language models.

## 7. AI Use Declaration
AI assistance was used for implementation support, debugging, test design and documentation. Changes were reviewed and verified through local automated tests and GitHub Actions.

The project also separates customer-facing responses from sensitive operations. Refund processing follows a controlled sequence: the agent retrieves the order, calculates the eligible refund and only then attempts to issue it. If the amount exceeds the allowed limit, the request is escalated instead. This design helps maintain policy compliance and reduces the risk of incorrect financial actions. The test suite and continuous integration workflow provide repeatable checks whenever code changes are introduced.
