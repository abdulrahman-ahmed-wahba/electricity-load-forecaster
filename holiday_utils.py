import holidays


def get_holiday_dates(country_code, first_year, last_year):
    if not country_code:
        return None
    try:
        calendar = holidays.country_holidays(country_code, years=range(first_year, last_year + 1))
    except Exception:
        return None
    return sorted(calendar.keys())
