# ai-spoon

Learning and practising AI concepts, one small project at a time. Each project has its own folder and a README that assumes you are new to the topic.

| Project | Concept | What it does | Diagrams |
| --- | --- | --- | --- |
| [hr-assistant](hr-assistant/README.md) | RAG with LangChain | Answers employees' questions from company policies | [Architecture](hr-assistant/docs/architecture/architecture-diagrams.md) |

New here? Open a project's README and follow it from the top. Every project starts with Docker:

```bash
cd hr-assistant
cp .env.example .env             # then add your LLM key
docker compose up -d --build
```

Using an AI coding agent? Its instructions are in [AGENTS.md](AGENTS.md).
