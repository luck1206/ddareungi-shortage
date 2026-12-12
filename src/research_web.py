"""Official F replay entry point. Run from repository root:
python -m src.research_web --help
Historical independent D workflows remain in src/export_rebuild_replay.py.
"""
from web_research.prepare_research import main

if __name__ == "__main__":
    main()
