# letter_writer — API Reference (port 5012)

## POST /generate (v2 — primary endpoint)
Generates a per-job cover letter as a **PDF binary**. Receives all data as one combined string.

### Request
```json
{
  "text": "CANDIDATE PROFILE:\nName: Elias Nhunzwe\nEmail: elias@example.com\nLocation: Stockholm, Sweden\nLanguages: English, Swedish\nTarget roles: Frontend Developer\n\nQ: Describe your experience\nA: 3 years React at Spotify\n\nCV CONTENT:\n[full CV text here]\n\nJOB TITLE: Frontend Developer at Klarna\n\nJOB DESCRIPTION:\nWe are looking for a senior frontend developer with React experience..."
}
```

### Response
- Content-Type: `application/pdf`
- Body: raw PDF binary bytes

### Scripts usage
`scripts/services/letter_writer_service.py` combines user data + CV + job info into one string,
sends to this endpoint, receives PDF bytes, stores in `main_cover_letter_base.letter_pdf` (BYTEA)
tied to user_id + job_id.

---