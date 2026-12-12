"""支持 ``python -m pcb_rag.cleaning`` 直接调用。"""

from pcb_rag.cleaning.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
