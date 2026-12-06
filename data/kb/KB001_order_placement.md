# KB001 — Placing and Managing Orders
Document ID: KB001
Domain: E-commerce orders and returns
Version: 1.0
Effective date: 2026-01-01
Codes: ORD-100, ORD-101, ORD-102


## Policy and service guidance
An order is created after checkout is confirmed. The system assigns an order reference such as ORD-100. Customers can review order status in their account. Orders may contain several items and may be split into multiple shipments. Support must distinguish the parent order from shipment references. A payment debit without a confirmed order requires reconciliation, not an assumption that the order exists.


## Operational guidance 1
Operational checklist: identify the user's actual request, collect only required identifiers, and retrieve the latest relevant record. Explain the result in plain language. Separate a general policy from the status of an individual transaction. If a live status is requested, use the relevant database or service tool rather than treating this document as a live record.


## Operational guidance 2
Conversation handling: retain useful task state across follow-up messages. If a customer says 'And for Saturday?' after discussing a delivery slot, interpret it as a date update only when the active task state supports that interpretation. If the reference or date is ambiguous, ask one focused clarification question rather than guessing.


## Operational guidance 3
Write safety: searches and lookups are read-only. Cancellation, booking, rescheduling, and other changes are database writes. Before a write, state the exact order, item, date, and action, then wait for explicit confirmation. A question about whether an action is possible is not authorization to perform it.


## Operational guidance 4
Grounding: answer from the retrieved document or a verified tool result. Cite the document ID in the response where appropriate. If the knowledge base does not contain the requested fact, say that it is unavailable and offer an approved escalation. Never invent an order, payment, refund, return, shipment, slot, inventory result, or support case.


## Operational guidance 5
Privacy: do not request or store passwords, one-time passcodes, full payment-card numbers, security codes, or bank credentials. Avoid exposing personal details unrelated to the user's request. Store only appropriate stable preferences in semantic memory and relevant timestamped events in episodic memory.


## Example customer language
English: 'Please check my order status.' Hindi: 'Mera order kahan hai?' Hinglish: 'Mera refund kab tak aayega?' The assistant should identify the intent, preserve supplied identifiers, and use the relevant tool or policy. An example phrase is illustrative and is not itself proof of an order or transaction state.


## Assistant response requirements
Use concise, grounded language. State what is known, what remains unverified, and what the customer can do next. Do not merge historical policy with current policy. Do not perform a database write without explicit confirmation. If required information is missing, ask a focused question. These requirements apply to English, Hindi, and Hinglish.
