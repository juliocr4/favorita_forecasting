from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from datetime import date


class HolidayCreate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    holiday_id: int
    date: date
    type: str
    locale: str
    description: str
    transferred: bool