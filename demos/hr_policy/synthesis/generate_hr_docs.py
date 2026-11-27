"""Reproducible generator for Demo A (HR Policy Assistant) synthetic PDFs."""

from __future__ import annotations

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
                "SYNTHETIC DEMONSTRATION DOCUMENT - FOR TESTING ONLY (NOT A REAL COMPANY POLICY)",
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


def generate_hr_documents(docs_dir: Path | None = None) -> list[Path]:
    target_dir = docs_dir or Path("demos/hr_policy/documents")

    leave_pdf = target_dir / "shore_staff_leave_policy.pdf"
    leave_pages = [
        [
            (
                "1. Scope and Eligibility (Policy ID: HR-LV-2026)",
                "This Employee Leave Policy applies exclusively to permanent and fixed-term shore-based office "
                "employees of BlueWave Marine Logistics Ltd. (synthetic demonstration entity). Offshore vessel crew, "
                "seafarers, and marine contractors are governed by separate maritime collective agreements not covered here.",
            ),
            (
                "2. Annual Paid Leave Entitlement",
                "Full-time shore staff receive 24 working days of paid annual leave per calendar year, accruing at "
                "2.0 working days per completed month of service. Part-time shore employees accrue annual leave on a "
                "pro-rata basis according to contracted weekly hours. Up to 5 unused annual leave days may be carried "
                "over into the next calendar year, provided they are used before March 31. Unused days beyond 5 days "
                "or unspent after March 31 expire unless prevented by documented business-critical project deferral.",
            ),
            (
                "3. Leave Request Notice Periods",
                "Requests for 1 to 3 consecutive annual leave days require at least 5 working days' advance notice in "
                "the HR portal. Requests exceeding 3 consecutive days require at least 15 working days' advance notice "
                "and written approval from the employee's line manager.",
            ),
        ],
        [
            (
                "4. Paid Sick Leave and Medical Certification",
                "Shore staff are entitled to up to 12 paid sick leave days per calendar year. Employees must notify "
                "their line manager before 09:30 on the first day of absence. A licensed medical certificate is mandatory "
                "for any sick absence exceeding 2 consecutive working days, or when sick leave occurs immediately before "
                "or after a public holiday.",
            ),
            (
                "5. Parental and Bereavement Leave",
                "Employees with at least 6 months of continuous shore service qualify for 16 weeks of fully paid "
                "maternity leave or 4 weeks of paid paternity/partner leave, to be taken within 12 months of birth or "
                "adoption placement. Additionally, shore staff receive up to 5 paid days of compassionate/bereavement "
                "leave upon the death of an immediate family member (spouse, child, parent, or sibling).",
            ),
            (
                "6. Unpaid Leave and Explicit Policy Exclusions",
                "Unpaid personal leave up to 20 working days per year may be approved by the HR Director only after "
                "annual leave is exhausted. This policy explicitly does NOT cover salary bands, annual bonuses, health "
                "insurance claim reimbursements, or offshore seafarer rotation schedules.",
            ),
        ],
    ]

    attendance_pdf = target_dir / "shore_staff_attendance_policy.pdf"
    attendance_pages = [
        [
            (
                "1. Standard Shore Working Hours (Policy ID: HR-AT-2026)",
                "Standard full-time shore working hours are 40 hours per week, Monday through Friday. Core collaboration "
                "hours are 10:00 to 16:00, during which all shore employees must be reachable. Employees may select a "
                "flexible start time between 08:00 and 10:00 and finish after completing an 8-hour workday plus an "
                "unpaid 30-minute lunch break (e.g., 09:00 to 17:30).",
            ),
            (
                "2. Grace Period and Tardiness Tracking",
                "A 15-minute grace period applies after an employee's scheduled start time. Arrivals more than 15 minutes "
                "past the scheduled start time without prior manager notice are logged as unexcused tardiness. Accumulating "
                "3 unexcused late arrivals within any rolling 30-day period triggers a formal written HR attendance warning.",
            ),
            (
                "3. Hybrid and Remote Work Policy",
                "Shore employees who have completed their 3-month probation period may work remotely up to 2 days per "
                "week on Tuesdays, Thursdays, or Fridays with prior line manager approval. Mondays and Wednesdays are "
                "mandatory in-office anchor days for all shore teams unless an executive medical exception is granted.",
            ),
        ],
        [
            (
                "4. Overtime and Compensatory Time Off",
                "Only non-exempt shore operations coordinators qualify for overtime compensation. All overtime must be "
                "pre-approved in writing by a department head before hours are worked. Approved weekday overtime is "
                "compensated at 1.25x hourly pay or equivalent time off; approved weekend or public-holiday work grants "
                "1.5x compensatory time off to be redeemed within 60 days.",
            ),
            (
                "5. Public Holidays and Travel Per-Diem Note",
                "BlueWave Marine Logistics observes 11 national public holidays per calendar year for shore offices. "
                "When a public holiday falls on a weekend, an alternate Monday off is designated. Note: Business travel "
                "per-diem rates and flight booking classes are governed separately by the Finance Corporate Travel Policy, "
                "which is not part of this HR policy set.",
            ),
        ],
    ]

    _write_pdf(leave_pdf, "BlueWave Marine Logistics - Shore Staff Leave Policy (Synthetic)", leave_pages)
    _write_pdf(attendance_pdf, "BlueWave Marine Logistics - Shore Staff Attendance Policy (Synthetic)", attendance_pages)
    return [leave_pdf, attendance_pdf]


if __name__ == "__main__":
    created = generate_hr_documents()
    for p in created:
        print(f"Generated: {p}")
