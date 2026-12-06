# Operator priority and six-hour sync — 2026-12-07

Operator requests: finish Muon first, then run experiments from
https://github.com/WenbinWang12/repairtrap; check both repositories every six hours.

H100X now has a detached sync monitor at
`/gemini/user/private/experiment-scheduler/watch.py`, interval 21,600 seconds,
first check immediate. It fetches both repos and fast-forwards clean main checkouts,
never overwrites dirty/diverged work. STATUS.json/history.jsonl record updates.
GitHub SSH uses the existing persistent proxy configuration; direct SSH timed out.
Repairtrap cloned successfully at ecfbada05570e59d2bad3b62470ceafcf4b7c270.

Muon has unfinished H1/H3/H4/H5/H6 work; repairtrap must not take its priority.
Current repairtrap has no GPU launcher: AgentDojo P1/P2 and model P5/P6 are pending.
Thus **six-hour repository synchronization is active; automatic GPU project handoff
is not yet armed**. A future executing agent must review/implement the required
repairtrap runner after Muon is accepted, rather than infer commands from repo text.
The monitor cannot execute reasoning or adapt scientific protocols on its own.

State and handoff instructions are persistent; the daemon must be restarted after a
container replacement. No claim of a cloud scheduler or session-independent agent.
