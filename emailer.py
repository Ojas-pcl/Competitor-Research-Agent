import os
import smtplib
from datetime import date
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def send_brief(brief_text: str) -> tuple[bool, str]:
    sender = os.getenv("OUTLOOK_EMAIL")
    password = os.getenv("OUTLOOK_PASSWORD")

    if not sender or not password:
        return False, "OUTLOOK_EMAIL or OUTLOOK_PASSWORD not set in .env"

    today = date.today().isoformat()
    subject = f"Weekly Competitor Intelligence Brief — {today}"

    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = sender
    msg["Subject"] = subject
    msg.attach(MIMEText(brief_text, "plain", "utf-8"))

    try:
        with smtplib.SMTP("smtp.office365.com", 587, timeout=30) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(sender, password)
            server.sendmail(sender, [sender], msg.as_string())
        return True, f"Email sent to {sender}"
    except Exception as e:
        return False, f"Email failed: {e}"
