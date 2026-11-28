"""Generate the bundled sample PDF: a short handbook for a fictional company.

Run from the backend folder:  python sample/make_sample.py
Requires reportlab (a dev dependency; it is not needed at runtime).
"""

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent / "sample-handbook.pdf"

PAGES = [
    (
        "Larkspur Robotics Employee Handbook",
        [
            (
                "About this handbook",
                "Larkspur Robotics is a fictional company, and this handbook is "
                "sample content for demonstrating document question answering. "
                "It describes how the company works day to day. The People team "
                "reviews the handbook every January and publishes changes in the "
                "internal newsletter.",
            ),
            (
                "Working hours",
                "The standard working week is 37.5 hours. Core hours are 10:00 to "
                "15:00 local time, Monday to Thursday, and everyone is expected to "
                "be reachable during them. Outside core hours employees choose "
                "their own schedule. Fridays have no core hours and no recurring "
                "meetings.",
            ),
            (
                "Remote work",
                "Employees may work remotely up to three days per week. Teams "
                "choose one shared office day each week, called the anchor day. "
                "Working from another country is allowed for up to 30 days per "
                "calendar year and must be approved by a manager at least two "
                "weeks in advance.",
            ),
        ],
    ),
    (
        "Time off",
        [
            (
                "Annual leave",
                "Full-time employees receive 25 days of paid annual leave per "
                "year, plus public holidays. Up to five unused days can be "
                "carried over into the next year and must be used by 31 March. "
                "Leave requests longer than five consecutive days need three "
                "weeks of notice.",
            ),
            (
                "Sick leave",
                "Employees receive up to 10 days of paid sick leave per year. A "
                "doctor's note is required for absences longer than three "
                "consecutive working days. Sick leave does not carry over.",
            ),
            (
                "Parental leave",
                "Larkspur Robotics offers 16 weeks of fully paid parental leave "
                "to all new parents, including adoptive parents. The leave can "
                "be taken in up to two blocks within the first 12 months.",
            ),
        ],
    ),
    (
        "Expenses and equipment",
        [
            (
                "Expense claims",
                "Expense claims must be submitted within 30 days of the purchase "
                "and include an itemised receipt. Claims under 75 dollars are "
                "approved automatically. Larger claims need manager approval, "
                "and reimbursement is paid with the next monthly payroll.",
            ),
            (
                "Home office allowance",
                "New employees receive a one-time home office allowance of 600 "
                "dollars for furniture and accessories. Laptops are provided by "
                "the company and replaced every three years.",
            ),
            (
                "Learning budget",
                "Each employee has an annual learning budget of 1,500 dollars "
                "for courses, books and conferences. Unused budget does not "
                "carry over, and certification exam fees are covered separately "
                "by the company.",
            ),
            (
                "Security",
                "All laptops must use full-disk encryption and a password "
                "manager. Lost or stolen devices must be reported to the "
                "security team within one hour by emailing "
                "security@larkspur-robotics.example.",
            ),
        ],
    ),
]


def build() -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=11, leading=16)
    story = []
    for number, (title, sections) in enumerate(PAGES):
        if number:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Title"]))
        story.append(Spacer(1, 0.2 * inch))
        for heading, text in sections:
            story.append(Paragraph(heading, styles["Heading2"]))
            story.append(Paragraph(text, body))
            story.append(Spacer(1, 0.12 * inch))
    SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        title="Larkspur Robotics Employee Handbook (sample)",
        leftMargin=inch,
        rightMargin=inch,
        topMargin=inch,
        bottomMargin=inch,
    ).build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
