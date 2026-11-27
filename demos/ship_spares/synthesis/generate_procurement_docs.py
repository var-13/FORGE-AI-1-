"""Reproducible generator for Demo B (Ship-Spares Procurement Assistant) synthetic CSV & PDFs."""

from __future__ import annotations

import csv
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


def _write_pdf(out_path: Path, title: str, sections: list[list[tuple[str, str]]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, title=title)
    styles = getSampleStyleSheet()
    banner_style = ParagraphStyle(
        "Banner",
        parent=styles["Normal"],
        fontSize=8,
        textColor="#8B0000",
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "PolicyBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    story = []
    for page_idx, page_sections in enumerate(sections, start=1):
        story.append(
            Paragraph(
                "SYNTHETIC DEMONSTRATION DOCUMENT - FOR TESTING ONLY (NOT REAL SUPPLIER TERMS)",
                banner_style,
            )
        )
        if page_idx == 1:
            story.append(Paragraph(title, styles["Title"]))
            story.append(Spacer(1, 8))

        for heading, body in page_sections:
            story.append(Paragraph(heading, heading_style))
            story.append(Paragraph(body, body_style))

        if page_idx < len(sections):
            story.append(PageBreak())

    doc.build(story)


def generate_procurement_documents(docs_dir: Path | None = None) -> list[Path]:
    target_dir = docs_dir or Path("demos/ship_spares/documents")
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / "spares_catalogue.csv"
    rows = [
        ["SP-ME-101", "Main Engine Fuel Injector Nozzle", "Fuel System", "MAN B&W 6S50MC", "1450.00", "14", "7", "SUP-NORDIC", "2", "OEM certified; synthetic test SKU"],
        ["SP-ME-102", "Cylinder Liner Chrome Plated", "Power Unit", "MAN B&W 6S50MC", "6800.00", "3", "21", "SUP-NORDIC", "1", "Heavy lift crating required"],
        ["SP-ME-103", "Exhaust Valve Spindle Nimonic", "Valves", "Wartsila RT-flex58T", "2150.00", "8", "10", "SUP-NORDIC", "2", "Supplied with seat ring inspection cert"],
        ["SP-ME-104", "Piston Ring Set Compression", "Power Unit", "Wartsila RT-flex58T", "920.00", "22", "5", "SUP-PACIFIC", "4", "Eligible for bulk tier discount"],
        ["SP-TC-201", "Turbocharger Rotor Bearing Kit", "Turbocharger", "ABB TPL77-B", "3400.00", "5", "12", "SUP-NORDIC", "1", "Precision balanced assembly"],
        ["SP-TC-202", "Turbocharger Nozzle Ring", "Turbocharger", "ABB TPL77-B", "4100.00", "2", "18", "SUP-NORDIC", "1", "Emergency air dispatch eligible"],
        ["SP-PM-301", "Bilge Pump Mechanical Seal", "Pumps", "Grundfos NK 80-200", "285.00", "40", "3", "SUP-PACIFIC", "5", "Standard nitrile-carbide seal"],
        ["SP-PM-302", "Sea Water Cooling Impeller Bronze", "Pumps", "Azcue BT-IL52", "640.00", "11", "9", "SUP-PACIFIC", "2", "Corrosion-resistant NiAl bronze"],
        ["SP-PR-401", "Fuel Purifier Bowl O-Ring Kit", "Purifier", "Alfa Laval S830", "165.00", "55", "2", "SUP-PACIFIC", "5", "Viton high-temp elastomer"],
        ["SP-PR-402", "Lube Oil Purifier Vertical Shaft", "Purifier", "Alfa Laval S830", "1890.00", "4", "14", "SUP-NORDIC", "1", "Includes upper/lower ball bearings"],
        ["SP-FL-501", "Duplex Lube Oil Filter Element 25um", "Filtration", "Boll & Kirch 6.61", "95.00", "120", "2", "SUP-PACIFIC", "10", "Bulk discount applies >=10 units"],
        ["SP-FL-502", "Fine Fuel Filter Cartridge 10um", "Filtration", "Boll & Kirch 6.46", "78.00", "90", "2", "SUP-PACIFIC", "10", "Bulk discount applies >=10 units"],
        ["SP-AUX-601", "Auxiliary Gen Cylinder Head Gasket", "Auxiliary Engine", "Yanmar 6EY22AL", "310.00", "16", "6", "SUP-PACIFIC", "2", "Custom composite gasket - non-returnable"],
        ["SP-AUX-602", "Starting Air Compressor Valve Plate", "Air System", "Sperre HL2/140", "490.00", "9", "8", "SUP-NORDIC", "2", "Includes spring kit"],
        ["SP-EL-701", "Exhaust Gas Temp Thermocouple K-Type", "Sensors", "Universal Marine", "140.00", "30", "4", "SUP-PACIFIC", "4", "600mm armored probe"],
        ["SP-EL-702", "Crankcase Oil Mist Detector Sensor", "Safety", "Schaller Visatron VN215", "1280.00", "6", "10", "SUP-NORDIC", "1", "Class approval certificate included"],
        ["SP-VL-801", "Emergency Fire Pump Check Valve DN100", "Valves", "Econosto PN16", "875.00", "7", "7", "SUP-NORDIC", "1", "SOLAS compliant brass body"],
        ["SP-VL-802", "Ballast Butterfly Valve Actuator", "Valves", "Danfoss Marine F10", "1120.00", "0", "15", "SUP-PACIFIC", "1", "Currently out of stock; reorder lead 15 days"],
    ]

    headers = [
        "part_number",
        "part_name",
        "category",
        "compatible_engine",
        "unit_price_usd",
        "stock_qty",
        "lead_time_days",
        "primary_supplier_code",
        "min_order_qty",
        "notes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)

    nordic_pdf = target_dir / "supplier_a_nordic_marine.pdf"
    nordic_pages = [
        [
            (
                "1. Supplier Profile (Code: SUP-NORDIC)",
                "Nordic Marine Spares AS (Bergen, Norway) supplies OEM-certified main engine, turbocharger, safety, "
                "and SOLAS valve spares for European and Atlantic vessel dry-dockings (synthetic test supplier).",
            ),
            (
                "2. Payment Terms and Incoterms",
                "Standard payment terms are Net 45 days from invoice date, payable in USD or EUR. Standard delivery "
                "Incoterms are FOB Bergen or CIF Rotterdam. Minimum order value is USD 500 per purchase order.",
            ),
            (
                "3. Emergency Vessel-Down (AOG) Dispatch",
                "For urgent Vessel-Down breakdowns, SUP-NORDIC offers 24-hour priority air-freight dispatch from "
                "Bergen warehouse subject to an 18% emergency dispatch surcharge on total parts value.",
            ),
        ],
        [
            (
                "4. OEM Warranty and Certifications",
                "All OEM-certified parts supplied by SUP-NORDIC carry a 12-month warranty from installation date or "
                "18 months from delivery date, whichever occurs first. Class inspection certificates (DNV/LR) are "
                "included at no extra cost for power-unit and safety items.",
            ),
            (
                "5. Explicit Exclusions",
                "SUP-NORDIC pricing and contracts explicitly exclude destination port customs brokerage fees, import "
                "duties, hazardous refrigerant air transport, and onboard installation or commissioning labor.",
            ),
        ],
    ]

    pacific_pdf = target_dir / "supplier_b_pacific_propulsion.pdf"
    pacific_pages = [
        [
            (
                "1. Supplier Profile (Code: SUP-PACIFIC)",
                "Pacific Propulsion Supply Pte Ltd (Jurong Port, Singapore) provides fast-moving filtration, purifier, "
                "pump, and auxiliary engine spares across Asia-Pacific bunkering hubs (synthetic test supplier).",
            ),
            (
                "2. Payment Terms and Port Hubs",
                "Standard payment terms are Net 30 days in USD. Supported Incoterms are FOB Singapore and DDP Port Klang. "
                "Orders confirmed before 14:00 SGT ship same business day for in-stock SKUs.",
            ),
            (
                "3. Volume Discount Schedule",
                "SUP-PACIFIC grants a 5% volume discount on single-SKU order quantities of 10 to 24 units, and a 10% "
                "volume discount on single-SKU order quantities of 25 units or more.",
            ),
        ],
        [
            (
                "4. Return Policy and Non-Returnable Items",
                "Unopened standard catalogue items may be returned within 30 calendar days of delivery with a 15% "
                "restocking fee. Custom composite gaskets (such as SP-AUX-601) and opened elastomer seal kits are "
                "strictly non-returnable.",
            ),
            (
                "5. Calibration and Scope Limitations",
                "High-pressure fuel-system calibration tolerances require OEM field-engineer sign-off, which is not "
                "covered in SUP-PACIFIC's commercial supply agreement. Installation labor and destination customs "
                "clearance fees are also excluded.",
            ),
        ],
    ]

    _write_pdf(nordic_pdf, "SUP-NORDIC - Nordic Marine Spares AS Terms (Synthetic)", nordic_pages)
    _write_pdf(pacific_pdf, "SUP-PACIFIC - Pacific Propulsion Supply Terms (Synthetic)", pacific_pages)
    return [csv_path, nordic_pdf, pacific_pdf]


if __name__ == "__main__":
    created = generate_procurement_documents()
    for p in created:
        print(f"Generated: {p}")
