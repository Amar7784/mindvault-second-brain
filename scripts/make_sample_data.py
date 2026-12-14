"""Regenerate the sample vaults in data/vaults/: screenshots (PNG), a text PDF and a scanned PDF.

Everything here is invented for the demo: Quillstack, Hostbridge Cloud, Palmline Air, Casa do Rio
and every person named are fictional.

    pip install reportlab
    python scripts/make_sample_data.py
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
VAULTS = ROOT / "data" / "vaults"

FONT_DIRS = ["/usr/share/fonts/truetype/liberation", "/Library/Fonts", "C:/Windows/Fonts"]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["LiberationSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"] if bold else \
        ["LiberationSans-Regular.ttf", "Arial.ttf", "arial.ttf"]
    for d in FONT_DIRS:
        for n in names:
            if Path(d, n).exists():
                return ImageFont.truetype(str(Path(d, n)), size)
    return ImageFont.load_default(size)


INK, MUTED, LINE, BG, ACCENT = (24, 32, 44), (102, 112, 125), (225, 230, 235), (255, 255, 255), (79, 70, 229)


def window(width: int, height: int, title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """A plain app-window frame, so the PNGs look like real screenshots."""
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 44], fill=(241, 243, 246))
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse([18 + i * 22, 15, 32 + i * 22, 29], fill=c)
    d.text((width // 2, 22), title, fill=MUTED, font=font(15), anchor="mm")
    d.line([0, 44, width, 44], fill=LINE)
    return img, d


def wrap(text: str, f: ImageFont.FreeTypeFont, width: int, d: ImageDraw.ImageDraw) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if d.textlength(trial, font=f) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur] if cur else lines


# --------------------------------------------------------------------------- product-team vault
def pricing_page(path: Path) -> None:
    img, d = window(1100, 640, "quillstack.example/pricing")
    d.text((60, 80), "Quillstack pricing", fill=INK, font=font(34, True))
    d.text((60, 130), "Simple plans for teams that write things down. All plans include a 14-day free trial.",
           fill=MUTED, font=font(19))
    cols = [60, 260, 560, 760]
    heads = ["Plan", "Price", "Users", "Storage"]
    rows = [
        ["Starter", "$12 per user / month", "Up to 5 users", "10 GB"],
        ["Team", "$29 per user / month", "Up to 50 users", "100 GB"],
        ["Enterprise", "Custom pricing", "Unlimited users", "Unlimited"],
    ]
    y = 200
    d.rectangle([40, y - 14, 1060, y + 34], fill=(245, 246, 250))
    for x, h in zip(cols, heads):
        d.text((x, y), h, fill=MUTED, font=font(18, True))
    for row in rows:
        y += 70
        d.line([40, y - 20, 1060, y - 20], fill=LINE)
        for i, (x, cell) in enumerate(zip(cols, row)):
            d.text((x, y), cell, fill=INK, font=font(21, i == 0))
    y += 90
    for line in ["Annual billing saves 20% on Starter and Team.",
                 "Team adds single sign-on (SSO) as a $4 per user add-on.",
                 "Enterprise includes SAML SSO, audit logs and a 99.9% uptime SLA."]:
        d.text((60, y), "•  " + line, fill=INK, font=font(19))
        y += 38
    d.rounded_rectangle([60, y + 20, 290, y + 70], radius=10, fill=ACCENT)
    d.text((175, y + 45), "Start free trial", fill=(255, 255, 255), font=font(19, True), anchor="mm")
    img.save(path)


def chat_screenshot(path: Path, title: str, channel: str, messages: list[tuple[str, str, str]],
                    width: int = 1000) -> None:
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    body_font, name_font = font(19), font(19, True)
    blocks = [(n, t, wrap(m, body_font, width - 170, probe)) for n, t, m in messages]
    height = 130 + sum(60 + 28 * len(b[2]) for b in blocks) + 40
    img, d = window(width, height, title)
    d.text((40, 66), channel, fill=INK, font=font(22, True))
    d.line([0, 108, width, 108], fill=LINE)
    y = 130
    palette = [(99, 102, 241), (16, 185, 129), (245, 158, 11), (236, 72, 153)]
    for name, time, lines in blocks:
        color = palette[sum(map(ord, name)) % len(palette)]
        d.rounded_rectangle([40, y, 84, y + 44], radius=8, fill=color)
        d.text((62, y + 22), name[0], fill=(255, 255, 255), font=font(20, True), anchor="mm")
        d.text((104, y), name, fill=INK, font=name_font)
        d.text((104 + d.textlength(name, font=name_font) + 14, y + 2), time, fill=MUTED, font=font(15))
        for i, line in enumerate(lines):
            d.text((104, y + 30 + 28 * i), line, fill=INK, font=body_font)
        y += 60 + 28 * len(lines)
    img.save(path)


def roadmap_pdf(path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    s = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title="Quillstack Q4 2026 roadmap")
    table = Table([
        ["Item", "Owner", "Target"],
        ["Offline mode for desktop", "Daniel Brooks", "November 20"],
        ["AI meeting summaries (beta)", "Priya Nair", "December 4"],
        ["Public API v2", "Marta Silva", "Q1 2027"],
        ["Faster search on large workspaces", "Priya Nair", "December 15"],
    ], colWidths=[220, 130, 110])
    table.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.5, "#999999"),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story = [
        Paragraph("Quillstack Q4 2026 roadmap", s["Title"]),
        Paragraph("Prepared by the product team, September 2026.", s["Normal"]), Spacer(1, 12),
        Paragraph("Goals", s["Heading2"]),
        Paragraph("Our Q4 goal is to win more teams of 20 to 50 people. Offline mode and AI meeting summaries are "
                  "the two most requested features in sales calls this quarter.", s["Normal"]), Spacer(1, 10),
        Paragraph("Committed items", s["Heading2"]), table, Spacer(1, 10),
        Paragraph("AI meeting summaries will launch as a beta for Team and Enterprise plans only. "
                  "The beta is free until the end of January 2027.", s["Normal"]),
        PageBreak(),
        Paragraph("Risks", s["Heading2"]),
        Paragraph("Offline mode depends on the sync engine rewrite. If the rewrite slips past October 30, offline "
                  "mode moves to January 2027.", s["Normal"]), Spacer(1, 8),
        Paragraph("The mobile team is one engineer short until the new hire starts.", s["Normal"]),
        Paragraph("Not doing this quarter", s["Heading2"]),
        Paragraph("Whiteboards, a Linux desktop app and custom fonts are out of scope for Q4.", s["Normal"]),
    ]
    doc.build(story)


def scanned_agreement_pdf(path: Path) -> None:
    """A page with no text layer: rendered as a picture with a little noise and tilt, like a scan."""
    w, h = 1240, 1754  # A4 at 150 dpi
    img = Image.new("RGB", (w, h), (250, 249, 245))
    d = ImageDraw.Draw(img)
    y = 140
    d.text((w // 2, y), "SUPPORT AGREEMENT", fill=(30, 30, 30), font=font(40, True), anchor="mm")
    y += 50
    d.text((w // 2, y), "Hostbridge Cloud Ltd and Quillstack Inc", fill=(60, 60, 60), font=font(24), anchor="mm")
    y += 80
    clauses = [
        ("1. Term", "This agreement starts on September 1, 2026 and runs for 12 months. It renews automatically "
                    "for another 12 months unless either party cancels in writing with 60 days notice."),
        ("2. Response times", "Priority 1 incidents (service down): response within 1 hour, 24 hours a day, 7 days "
                              "a week. Priority 2 incidents (major feature broken): response within 4 business "
                              "hours. Priority 3 requests: response within 2 business days."),
        ("3. Service credits", "If Hostbridge misses a Priority 1 response target, Quillstack receives a credit of "
                               "10% of the monthly fee for each hour of delay, capped at 50% of that month's fee."),
        ("4. Fees", "The support fee is $2,400 per month, invoiced monthly in advance."),
        ("5. Contacts", "Support requests go to the Hostbridge support portal. Escalations go to the account "
                        "manager, Leo Hartmann."),
    ]
    body = font(26)
    for head, text in clauses:
        d.text((120, y), head, fill=(20, 20, 20), font=font(27, True))
        y += 46
        for line in wrap(text, body, w - 240, d):
            d.text((120, y), line, fill=(35, 35, 35), font=body)
            y += 38
        y += 30
    d.text((120, h - 220), "Signed for both parties on August 25, 2026.", fill=(40, 40, 40), font=body)
    rnd = random.Random(7)
    for _ in range(2500):  # speckle
        x, yy = rnd.randrange(w), rnd.randrange(h)
        d.point((x, yy), fill=(rnd.randrange(150, 220),) * 3)
    img = img.rotate(0.6, resample=Image.BICUBIC, fillcolor=(250, 249, 245)).filter(ImageFilter.GaussianBlur(0.6))
    img.save(path, "PDF", resolution=150.0)


# --------------------------------------------------------------------------- travel vault
def flight_confirmation(path: Path) -> None:
    img, d = window(1000, 700, "Inbox - Booking confirmed")
    d.text((50, 75), "Palmline Air", fill=(14, 116, 144), font=font(30, True))
    d.text((50, 120), "Your booking is confirmed. Have a great trip, Alex!", fill=INK, font=font(21))
    d.rounded_rectangle([50, 170, 950, 250], radius=12, fill=(240, 249, 255))
    d.text((80, 190), "Booking reference", fill=MUTED, font=font(17))
    d.text((80, 214), "QX7K2M", fill=INK, font=font(24, True))
    d.text((420, 190), "Passenger", fill=MUTED, font=font(17))
    d.text((420, 214), "Alex Morgan", fill=INK, font=font(22))
    rows = [
        ("Flight", "PL 482, London Gatwick (LGW) to Lisbon (LIS)"),
        ("Date", "Friday 16 October 2026"),
        ("Departs", "07:40 from Gatwick North Terminal"),
        ("Arrives", "10:15 local time in Lisbon"),
        ("Seat", "14C (aisle)"),
        ("Baggage", "1 cabin bag up to 10 kg. Checked bag not included."),
    ]
    y = 290
    for k, v in rows:
        d.text((80, y), k, fill=MUTED, font=font(19))
        d.text((260, y), v, fill=INK, font=font(20))
        y += 46
    d.line([50, y + 10, 950, y + 10], fill=LINE)
    d.text((80, y + 30), "Online check-in opens 24 hours before departure and closes 2 hours before.",
           fill=INK, font=font(18))
    d.text((80, y + 62), "Add a checked bag before check-in to pay the online price of 35 GBP.", fill=INK, font=font(18))
    img.save(path)


def hotel_pdf(path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    s = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, title="Casa do Rio booking")
    p = lambda t: Paragraph(t, s["Normal"])  # noqa: E731
    doc.build([
        Paragraph("Casa do Rio Guesthouse: booking confirmation", s["Title"]),
        p("Guest: Alex Morgan. Confirmation number 58213. Lisbon, Alfama district."), Spacer(1, 10),
        Paragraph("Your stay", s["Heading2"]),
        p("Arrival Friday 16 October 2026, departure Tuesday 20 October 2026 (4 nights). Double room with river view."),
        p("Check-in is from 15:00. Check-out is by 11:00. Early luggage drop-off is free from 09:00."),
        p("Breakfast is included and served from 08:00 to 10:30."),
        Paragraph("Payment", s["Heading2"]),
        p("Total price 540 EUR, paid in full on booking. The Lisbon city tax of 4 EUR per person per night is not "
          "included and is paid at the property."),
        Paragraph("Cancellation", s["Heading2"]),
        p("Free cancellation until 9 October 2026. After that date the first night (135 EUR) is charged."),
        Paragraph("Getting here", s["Heading2"]),
        p("From the airport, take the red metro line and change to the blue line, or a taxi of about 20 minutes."),
    ])


def write(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def main() -> None:
    product = VAULTS / "product-team"
    travel = VAULTS / "travel"
    for d in (product, travel):
        d.mkdir(parents=True, exist_ok=True)

    pricing_page(product / "pricing-page.png")
    chat_screenshot(product / "release-chat.png", "Team chat", "# release-v2-4", [
        ("Priya Nair", "10:02 AM", "The CSV export bug is fixed in v2.4.1. Root cause was a timezone offset in the "
                                   "date column."),
        ("Daniel Brooks", "10:05 AM", "Nice. The release moves to Thursday, October 8 because QA needs one more day "
                                      "on the mobile build."),
        ("Marta Silva", "10:09 AM", "Reminder: this release raises the API rate limit on the Team plan from 60 to "
                                    "120 requests per minute."),
        ("Priya Nair", "10:12 AM", "I will post the changelog in the help center once it ships."),
    ])
    roadmap_pdf(product / "q4-roadmap.pdf")
    scanned_agreement_pdf(product / "support-agreement-scan.pdf")
    write(product / "meeting-notes-2026-09-14.md", """
# Product sync, 14 September 2026

Attendees: Priya Nair, Daniel Brooks, Marta Silva, Jonas Weber

## Decisions
- The Chrome extension is dropped from Q4. Usage is under 3% of active teams, so the effort goes to offline mode.
- We will hire a second mobile engineer. Jonas opens the role this week.
- Enterprise trials get a named onboarding contact from October.

## Action items
- Daniel: share the sync engine rewrite plan by September 21.
- Marta: draft the Public API v2 changelog.
- Priya: run five customer interviews on AI meeting summaries before the beta.

## Notes
Churn on the Starter plan rose to 4.1% in August, mostly teams that never invited a second member.
""")

    flight_confirmation(travel / "flight-confirmation.png")
    hotel_pdf(travel / "hotel-booking.pdf")
    chat_screenshot(travel / "food-tips-chat.png", "Messages", "Sofia", [
        ("Sofia", "Tue 18:21", "For pastries go to Pastelaria Sol near the Belem tower. Get there before 9 or the "
                               "queue is long."),
        ("Sofia", "Tue 18:23", "Best dinner we had was Tasca do Miguel in Alfama. Cash only and no bookings, so "
                               "arrive at 19:00."),
        ("Alex", "Tue 18:30", "Perfect, adding both to the list. Any tips for Sintra?"),
        ("Sofia", "Tue 18:32", "Take the earliest train and do Pena Palace first. Wear proper shoes, it is all hills."),
    ], width=900)
    write(travel / "itinerary.md", """
# Lisbon trip plan, 16 to 20 October

## Day 1: Friday, Alfama
Land at 10:15, drop bags at Casa do Rio, then walk Alfama and ride tram 28. Dinner at Tasca do Miguel.

## Day 2: Saturday, Sintra
Train from Rossio station to Sintra, about 40 minutes, every 20 minutes. Pena Palace tickets are booked for 10:30.
Lunch in Sintra town, back by 18:00.

## Day 3: Sunday, Belem
Pastelaria Sol for breakfast, then the Belem tower and the Jeronimos monastery.

## Day 4: Monday, free day
Option A: beach day at Cascais (train from Cais do Sodre, 40 minutes). Option B: LX Factory and the river walk.

## Packing
- Travel adapter (type F), comfortable walking shoes, light rain jacket
- Cabin bag only, so liquids under 100 ml
""")
    print("Sample data written to", VAULTS)


if __name__ == "__main__":
    main()
