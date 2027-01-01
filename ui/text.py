"""
Times, sizes and small tables as text.
"""




def period_text(df) -> str:
    a, b = df.index[0], df.index[-1]
    if a.date() == b.date():
        return f"between {a:%H:%M:%S} and {b:%H:%M:%S} UT on {a.day} {a:%B %Y}"
    return f"between {a:%d %B %Y %H:%M} and {b:%d %B %Y %H:%M} UT"


def table_html(rows) -> str:
    return ("<table class='lab-stats'>" + "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
            + "</table>")


def duration_text(start, end) -> str:
    seconds = int((end - start).total_seconds())
    if seconds <= 0:
        return ""
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return " ".join(p for p in (f"{h} h" if h else "", f"{m} min" if m else "", f"{s} s" if s else "") if p)
