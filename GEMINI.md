<!-- GSD:project-start source:PROJECT.md -->
## Project

**VaidyaAI Backend**

A Python FastAPI backend server that powers a real-time doctor-patient conversation AI for rural India. A doctor speaks; every 30 seconds of audio is sent from an Android app to this laptop-hosted server, which transcribes the Hindi speech, extracts medical entities (medications, vitals, instructions, follow-ups) using Gemma 4 via Ollama, and at session end generates a structured prescription + patient-friendly plain Hindi summary. Built for the Kaggle Gemma 4 Hackathon 2026.

**Core Value:** **The ONE thing that must work:** A 30-second audio chunk of a doctor speaking in Hindi goes in → structured medication list + plain Hindi patient instructions come out, in under 20 seconds.

### Constraints

- Must match the Integration Contract exactly — no deviations in request/response schemas
- VAD runs on backend (Silero, ONNX), never on the phone
- Audio: WAV PCM-16, 16kHz, mono, 30s chunks, base64-encoded
- All state is in-memory (no DB for MVP)
- Must process 30s audio → JSON in < 20 seconds end-to-end
- No Android/Kotlin code — pure Python backend only
<!-- GSD:project-end -->

<!-- GSD:stack-start source:STACK.md -->
## Technology Stack

Technology stack not yet documented. Will populate after codebase mapping or first phase.
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd-quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd-debug` for investigation and bug fixing
- `/gsd-execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd-profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
