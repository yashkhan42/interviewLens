"""InterviewLens - semantic search over customer interview transcripts.

Built as a work-sample for Great Question. The design is opinionated around the
four things that make retrieval over *research interviews* hard (and that a
generic RAG pipeline gets wrong):

  1. Speaker-aware chunking      -> keep Q&A together, never split a turn
  2. Theme/intent retrieval      -> filter to the participant voice, not the moderator
  3. Citation-first results      -> every hit carries speaker + timestamp + source
  4. Measured, not vibes         -> an eval harness so design choices are testable
"""
__all__ = ["schema", "ingest", "chunking", "embedders", "index", "search", "eval", "llm"]
