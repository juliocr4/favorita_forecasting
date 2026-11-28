from __future__ import annotations

from pydantic import BaseModel, ConfigDict
from datetime import date


class TestCreate(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True)

    id: int
    date: date
    store_nbr: int
    family: str
    onpromotion: int