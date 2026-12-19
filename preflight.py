"""Verify imports and offline tests; fail loudly when dependencies are missing."""
import importlib
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODULES=('config','llm','conversation','board','rag.self_rag','tools.mcp_client','tools.mcp_server','streamlit','chromadb','sentence_transformers','langsmith')
if __name__=='__main__':
    os.environ['LANGSMITH_TRACING']='false'
    failed=[]
    for module in MODULES:
        try:
            importlib.import_module(module)
            print(f'IMPORT {module}: PASS',flush=True)
        except Exception as exc:
            print(f'IMPORT {module}: FAIL ({type(exc).__name__})',flush=True);failed.append(module)
    if failed: raise SystemExit('Install requirements first. Imports failed: '+', '.join(failed))
    raise SystemExit(subprocess.call([sys.executable,'-m','unittest','discover','-s','tests','-t','.','-v'],cwd=ROOT))
