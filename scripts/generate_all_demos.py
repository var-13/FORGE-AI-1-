"""Regenerate all synthetic demonstration datasets reproducibly."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demos.hr_policy.synthesis.generate_hr_docs import generate_hr_documents
from demos.ship_spares.synthesis.generate_procurement_docs import generate_procurement_documents


def main() -> None:
    hr_files = generate_hr_documents(ROOT / "demos/hr_policy/documents")
    proc_files = generate_procurement_documents(ROOT / "demos/ship_spares/documents")
    print("Demo A (HR Policy) files generated:")
    for f in hr_files:
        print(f"  - {f}")
    print("Demo B (Ship-Spares Procurement) files generated:")
    for f in proc_files:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
