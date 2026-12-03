from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from datetime import date


class HolidayCreate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    date: date
    type: str
    locale: str
    locale_name: str
    description: str
    transferred: bool