from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from datetime import date, datetime


class ForecastCreate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)
    forecast_date: datetime | None = None
    date: date
    store_nbr: int
    family: str
    sales: float
    onpromotion: int | None = None
    city: str | None = None
    state: str | None = None
    type_: str | None = None
    cluster: int | None = None
    is_local: bool | None = None
    is_regional: bool | None = None
    is_national: bool | None = None
    model: str
    model_version: str