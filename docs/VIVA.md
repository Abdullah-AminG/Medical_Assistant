# Short viva guide

**Problem:** A student needs a structured overview of a fictional medical case using multiple perspectives and research, instead of relying on one unsupported LLM answer. Users are students learning medical-information and agentic-system concepts.

**Why agentic?** User ka input har dafa same nahi hota. Main LLM context dekh kar decide karta hai: direct jawab, relevant clarification, memory recall, research, ya medical board. Graph allowed routes execute karta hai; har input par poora board nahi chalta.

**Patient Agent:** Conversation planner user ki stated facts ko Pydantic schema mein organize karta hai. Missing relevant information par natural question poochta hai. Facts model ke guess se add nahi hone chahiye.

**Supervisor / specialists:** LangGraph three roles coordinate karta hai. Cardiology heart/circulation, neurology brain/nerves, GP general health perspective. Har role initial opinion deta hai, phir doosre roles ki opinions par ek critique round. Supervisor agreement/disagreement/uncertainty combine karta hai. Output only verified explanations and safe care guidance.

**RAG:** Search query -> indexed medical passages -> model context -> answer with references. ChromaDB vectors store karta hai, MiniLM text ko numerical embeddings mein convert karta hai. CRAG local evidence insufficient ho to online search karta hai. Self-RAG supported explanation review karta hai. No fake references.

**MCP:** Research tools ka standard client-server protocol. Main process tool name and query bhejta hai; server retrieved passages, source metadata and warnings return karta hai. Actual calls UI activity mein show hoti hain.

**Memory:** Each chat has a thread ID; SQLite checkpointer state and messages persist karta hai. Recent turns plus bounded extractive older context and saved facts LLM ko milte hain. New chat = new patient/thread.

**Guardrails:** Local red-flag screening model se pehle; potential emergency par immediate advice. No definitive diagnosis or doses. Reject obvious identifiers before external traces. Fictional cases only. Human approval not used because tools do not execute treatment or consequential external actions.

**Live demo:** Use a fresh chat. Ask a definition and translate it; submit a fictional complete headache case, show actual tool/specialist activity, ask age/symptoms, then test an emergency in a separate chat. Show real LangSmith results, no made-up numbers. Prepare backup video of working UI.

**10-minute presentation:** 1 minute problem, 2 architecture, 2 backend/agents/tools, 3 demo, 1 evaluation, 1 limitations/conclusion. All members speak. Explain only features that have been executed and verified.
